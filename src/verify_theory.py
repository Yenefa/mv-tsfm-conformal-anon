"""Controlled synthetic Monte Carlo verification of Propositions 1, 2, and 3.

Produces results/theory_verification.json with exact analytic predictions alongside
empirical Monte Carlo estimates across multiple seeds.
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List
import numpy as np
from scipy.stats import binom, chi2, norm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.aggregators import (
    calibrate_system_aci,
    calibrate_system_oc,
    causal_channel_stats,
    compute_system_scores_and_analytic_alarms,
)

from src.paths import RES_ROOT

OUT_PATH = RES_ROOT / "theory_verification.json"
OUT_PATH.parent.mkdir(parents=True, exist_ok=True)


def gen_equicorrelated_gaussian(rng: np.random.Generator, n: int, d: int, rho: float) -> np.ndarray:
    if rho <= 0.0:
        return rng.standard_normal((n, d))
    z_common = rng.standard_normal((n, 1))
    z_indep = rng.standard_normal((n, d))
    return math.sqrt(rho) * z_common + math.sqrt(1.0 - rho) * z_indep


def exp_t1_bonferroni(D: int = 38, alpha: float = 0.05, trials: int = 20000) -> List[Dict]:
    """Verify Proposition 1a: Exact deterministic step barrier and randomized ramp cap."""
    rng = np.random.default_rng(202601)
    rows = []
    thr = alpha / D
    # Use direct exchangeable uniform rank representation (exact for continuous i.i.d. scores!)
    # Under H0, deterministic conformal p_d ~ Uniform{1/(N+1), ..., 1}, independent across d.
    # Under H1 (k=1 infinite-SNR on channel 0), p_det[0] = 1/(N+1), p_rand[0] ~ Uniform(0, 1/(N+1)).
    for N in [50, 100, 200, 400, 600, 758, 759, 800, 1000]:
        # Null draws
        r_null = rng.integers(1, N + 2, size=(trials, D))
        p_det_null = r_null / (N + 1.0)
        p_rand_null = (r_null - 1.0 + rng.random((trials, D))) / (N + 1.0)

        det_far = float(np.mean(np.min(p_det_null, axis=1) <= thr))
        rand_far = float(np.mean(np.min(p_rand_null, axis=1) <= thr))

        # k=1 infinite-SNR anomaly on channel 0
        p_det_alt = p_det_null.copy()
        p_det_alt[:, 0] = 1.0 / (N + 1.0)
        p_rand_alt = p_rand_null.copy()
        p_rand_alt[:, 0] = rng.random(trials) / (N + 1.0)

        det_pow = float(np.mean(np.min(p_det_alt, axis=1) <= thr))
        rand_pow = float(np.mean(np.min(p_rand_alt, axis=1) <= thr))

        # Exact closed-form formulas
        th_det_pow = 1.0 if (1.0 / (N + 1.0) <= thr + 1e-15) else 0.0
        q_attrib = min(1.0, alpha * (N + 1.0) / D)
        far_null_exact_rand = 1.0 - (1.0 - thr) ** D
        far_null_other_rand = 1.0 - (1.0 - thr) ** (D - 1)
        th_rand_pow = 1.0 - (1.0 - q_attrib) * (1.0 - far_null_other_rand)

        rows.append({
            "N": N,
            "D": D,
            "alpha": alpha,
            "det_far_mc": round(det_far, 5),
            "det_pow_mc": round(det_pow, 5),
            "det_pow_theory": round(th_det_pow, 5),
            "rand_far_mc": round(rand_far, 5),
            "rand_far_theory": round(far_null_exact_rand, 5),
            "rand_pow_mc": round(rand_pow, 5),
            "rand_pow_theory": round(th_rand_pow, 5),
            "rand_attrib_cap": round(q_attrib, 5),
        })
    return rows


def exp_t2_combiners_and_flat_channels(D: int = 38, alpha: float = 0.05) -> List[Dict]:
    """Verify Proposition 1b/1c using REAL causal conformal p-values on correlated Gaussian scores."""
    rng = np.random.default_rng(202602)
    rows = []
    cct_thr = math.tan(math.pi * (0.5 - alpha))
    fis_thr = float(chi2.ppf(1.0 - alpha, df=2 * D))

    for N in [100, 200, 400, 800]:
        for rho in [0.0, 0.5, 0.8]:
            for m_flat in [0, 10]:
                # Simulate true causal rolling stream of length N + 4000
                T = N + 4000
                d_live = D - m_flat
                s_live = np.abs(gen_equicorrelated_gaussian(rng, T, d_live, rho))
                if m_flat > 0:
                    s_all = np.hstack([s_live, np.zeros((T, m_flat), dtype=np.float64)])
                else:
                    s_all = s_live

                stats = causal_channel_stats(s_all, n_ch=N, seed=42)
                an, _ = compute_system_scores_and_analytic_alarms(stats, n_ch=N, alpha=alpha)

                # k=1 infinite-SNR anomaly injected cleanly at evaluation step (without contaminating window):
                # Channel 0 score > max(window) => p_det[:,0] = 1/(N+1), p_rand[:,0] ~ U(0, 1/(N+1)), p_mid[:,0] = 0.5/(N+1)
                n_eval = stats["p_det"].shape[0]
                p_det_a = stats["p_det"].copy()
                p_det_a[:, 0] = 1.0 / (N + 1.0)
                p_rand_a = stats["p_rand"].copy()
                p_rand_a[:, 0] = rng.random(n_eval) / (N + 1.0)
                p_mid_a = stats["p_midflat"].copy()
                p_mid_a[:, 0] = 0.5 / (N + 1.0)

                bonf_det_pow = float(np.mean(np.min(p_det_a, axis=1) <= alpha / D))
                bonf_rand_pow = float(np.mean(np.min(p_rand_a, axis=1) <= alpha / D))
                fis_pow = float(np.mean(-2.0 * np.sum(np.log(np.clip(p_det_a, 1e-15, 1.0)), axis=1) > fis_thr))
                raw_t = np.where(p_det_a >= 1.0 - 1e-15, -1e16, np.tan(math.pi * (0.5 - p_det_a)))
                cct_raw_pow = float(np.mean(np.mean(raw_t, axis=1) > cct_thr))
                p_clip_a = np.clip(p_det_a, 1.0 / (N + 1.0), N / (N + 1.0))
                cct_clip_pow = float(np.mean(np.mean(np.tan(math.pi * (0.5 - p_clip_a)), axis=1) > cct_thr))
                cct_mid_pow = float(np.mean(np.mean(np.tan(math.pi * (0.5 - np.clip(p_mid_a, 1e-12, 1.0 - 1e-12))), axis=1) > cct_thr))
                hmp_pow = float(np.mean((D / np.sum(1.0 / np.clip(p_det_a, 1e-15, 1.0), axis=1)) <= alpha))

                rows.append({
                    "N": N,
                    "rho": rho,
                    "m_flat": m_flat,
                    "bonf_det_far": round(float(np.mean(an["bonf_det"])), 4),
                    "bonf_det_pow": round(bonf_det_pow, 4),
                    "bonf_rand_far": round(float(np.mean(an["bonf_rand"])), 4),
                    "bonf_rand_pow": round(bonf_rand_pow, 4),
                    "fisher_far": round(float(np.mean(an["fisher"])), 4),
                    "fisher_pow": round(fis_pow, 4),
                    "cct_raw_far": round(float(np.mean(an["cct_raw"])), 4),
                    "cct_raw_pow": round(cct_raw_pow, 4),
                    "cct_clip_far": round(float(np.mean(an["cct_clip"])), 4),
                    "cct_clip_pow": round(cct_clip_pow, 4),
                    "cct_midflat_far": round(float(np.mean(an["cct_midflat"])), 4),
                    "cct_midflat_pow": round(cct_mid_pow, 4),
                    "hmp_far": round(float(np.mean(an["hmp"])), 4),
                    "hmp_pow": round(hmp_pow, 4),
                })
    return rows


def exp_t3_maxrank_ceiling(alpha: float = 0.05) -> List[Dict]:
    """Verify Proposition 2: Exact discrete Max-Rank ceiling saturation and strict vs non-strict dilemma."""
    rng = np.random.default_rng(202603)
    rows = []
    n_sys = 200
    rank_1idx = math.ceil((1.0 - alpha) * (n_sys + 1))  # 191
    need_hits = n_sys - rank_1idx + 1  # 10 ceiling hits in buffer forces Q_{1-alpha} == ceiling!

    for d_live in [38, 28]:
        for n_ch in [50, 100, 200, 400, 600, 740, 800, 1000, 1500]:
            p_ceil_exact = 1.0 - (n_ch / (n_ch + 1.0)) ** d_live
            p_sat_exact = float(binom.sf(need_hits - 1, n_sys, p_ceil_exact))
            # Simulate real causal sliding stream of length n_ch + n_sys + 4000
            T = n_ch + n_sys + 4000
            s = np.abs(rng.standard_normal((T, d_live)))
            stats = causal_channel_stats(s, n_ch=n_ch, seed=11)
            _, sc = compute_system_scores_and_analytic_alarms(stats, n_ch=n_ch, alpha=alpha)
            max_r = sc["max_rank"]
            ceil_val = math.log(n_ch + 1.0)
            emp_p_ceil = float(np.mean(max_r >= ceil_val - 1e-12))

            al_strict, thr_strict = calibrate_system_oc(max_r, n_sys=n_sys, alpha=alpha, strict=True)
            al_nonstr, _ = calibrate_system_oc(max_r, n_sys=n_sys, alpha=alpha, strict=False)
            emp_p_sat = float(np.mean(thr_strict >= ceil_val - 1e-12))

            # Infinite-SNR single-channel anomaly sets max_r = ceil_val:
            # strict '>' fires iff thr_strict < ceil_val (i.e. NOT saturated!)
            pow_strict_inf = float(np.mean(ceil_val > thr_strict + 1e-12))
            pow_nonstr_inf = float(np.mean(ceil_val >= thr_strict - 1e-12))

            rows.append({
                "d_live": d_live,
                "n_ch": n_ch,
                "n_sys": n_sys,
                "p_ceil_exact": round(p_ceil_exact, 4),
                "p_ceil_mc": round(emp_p_ceil, 4),
                "p_sat_exact": round(p_sat_exact, 4),
                "p_sat_mc": round(emp_p_sat, 4),
                "strict_far": round(float(np.mean(al_strict)), 4),
                "strict_inf_pow": round(pow_strict_inf, 4),
                "nonstr_far": round(float(np.mean(al_nonstr)), 4),
                "nonstr_inf_pow": round(pow_nonstr_inf, 4),
            })
    return rows


def exp_t4_smd_like_stress_test(alpha: float = 0.05) -> Dict:
    """Verify Proposition 3 in an SMD-like synthetic stress-test (5 seeds):
    D=38: 10 zero-IQR channels (with optional benign glitch p_glitch=0.005, g=0.5),
    3 correlated Gaussian blocks (21 channels, rho=0.7), 1 heavy-tailed Student-t3 block (7 channels, rho=0.7).
    Tests sparse k=1 (6 sigma) and dense k=5 (4 sigma) isolated anomaly bursts without confounding.
    """
    n_ch, n_sys = 200, 200
    methods = [
        "bonf_det", "bonf_rand", "fisher", "cct_raw", "cct_clip", "cct_midflat", "hmp",
        "max_raw", "l2_raw", "mean_raw", "max_robustz",
        "max_rank_strict", "max_rank_nonstr", "topk_rank",
        "max_rex_eps", "max_wrex_tau1", "max_wrex", "max_wrex_tau10", "max_wrex_tauinf",
        "max_lrex", "topk_wrex", "topk_lrex", "lse_wrex", "max_wrex_aci", "max_lrex_aci",
    ]
    out = {}
    for scenario_name, p_glitch in [("clean_flat", 0.0), ("glitch_flat_p005", 0.005)]:
        per_method = {m: {"far": [], "rec_k1": [], "rec_k5": [], "med_thr": []} for m in methods}
        for seed in range(5):
            rng = np.random.default_rng(202610 + seed)
            T = 4800
            # 3 Gaussian correlated blocks (7 ch each = 21) + 1 Student-t3 correlated block (7 ch) + 10 flat ch = 38
            blocks = []
            for b in range(3):
                blocks.append(np.abs(gen_equicorrelated_gaussian(rng, T, 7, 0.7)) * (1.0 + 0.5 * b))
            # Heavy-tailed correlated block (df=3)
            g_ht = gen_equicorrelated_gaussian(rng, T, 7, 0.7)
            chi_scale = np.sqrt(3.0 / rng.chisquare(3.0, size=(T, 1)))
            blocks.append(np.abs(g_ht * chi_scale) * 2.0)
            # 10 flat / zero-IQR channels with rare benign quantization glitches
            flat = np.zeros((T, 10), dtype=np.float64)
            if p_glitch > 0:
                mask = rng.random((T, 10)) < p_glitch
                flat[mask] = 0.5
            s = np.hstack(blocks + [flat])  # (T, 38)

            # Inject 20 isolated short sparse (k=1) and 20 isolated dense (k=5) bursts (length=3 each)
            # spaced every 100 steps starting after warmup (t >= 600) so buffers remain mostly nominal
            y_k1 = np.zeros(T, dtype=bool)
            y_k5 = np.zeros(T, dtype=bool)
            for idx in range(20):
                t0 = 600 + idx * 100
                s[t0 : t0 + 3, 0] += 6.0  # sparse k=1 on block-0 channel 0 (scale=1.0)
                y_k1[t0 : t0 + 3] = True
            for idx in range(20):
                t0 = 2700 + idx * 100
                s[t0 : t0 + 3, [0, 1, 7, 8, 14]] += 4.5  # dense k=5 across Gaussian blocks
                y_k5[t0 : t0 + 3] = True

            stats = causal_channel_stats(s, n_ch=n_ch, seed=100 + seed)
            an, sc = compute_system_scores_and_analytic_alarms(stats, n_ch=n_ch, alpha=alpha, tau=3.0)
            _, sc_t1 = compute_system_scores_and_analytic_alarms(stats, n_ch=n_ch, alpha=alpha, tau=1.0)
            _, sc_t10 = compute_system_scores_and_analytic_alarms(stats, n_ch=n_ch, alpha=alpha, tau=10.0)
            _, sc_tinf = compute_system_scores_and_analytic_alarms(stats, n_ch=n_ch, alpha=alpha, tau=math.inf)
            sc["max_wrex_tau1"] = sc_t1["max_wrex"]
            sc["max_wrex_tau10"] = sc_t10["max_wrex"]
            sc["max_wrex_tauinf"] = sc_tinf["max_wrex"]

            # Align all methods on common post-warmup evaluation horizon t >= n_ch + n_sys
            y_k1_e = y_k1[n_ch + n_sys :]
            y_k5_e = y_k5[n_ch + n_sys :]
            is_norm = ~(y_k1_e | y_k5_e)

            def record(mname: str, al: np.ndarray, thr: np.ndarray | None = None):
                per_method[mname]["far"].append(float(np.mean(al[is_norm])))
                per_method[mname]["rec_k1"].append(float(np.mean(al[y_k1_e])))
                per_method[mname]["rec_k5"].append(float(np.mean(al[y_k5_e])))
                per_method[mname]["med_thr"].append(float(np.median(thr)) if thr is not None else float("nan"))

            for mname in ("bonf_det", "bonf_rand", "fisher", "cct_raw", "cct_clip", "cct_midflat", "hmp"):
                record(mname, an[mname][n_sys:])

            for mname in (
                "max_raw", "l2_raw", "mean_raw", "max_robustz", "topk_rank", "max_rex_eps",
                "max_wrex_tau1", "max_wrex", "max_wrex_tau10", "max_wrex_tauinf",
                "max_lrex", "topk_wrex", "topk_lrex", "lse_wrex",
            ):
                al, thr = calibrate_system_oc(sc[mname], n_sys=n_sys, alpha=alpha, strict=True)
                record(mname, al, thr)

            al_rs, thr_rs = calibrate_system_oc(sc["max_rank"], n_sys=n_sys, alpha=alpha, strict=True)
            record("max_rank_strict", al_rs, thr_rs)
            al_rn, thr_rn = calibrate_system_oc(sc["max_rank"], n_sys=n_sys, alpha=alpha, strict=False)
            record("max_rank_nonstr", al_rn, thr_rn)
            al_aci, thr_aci = calibrate_system_aci(sc["max_wrex"], n_sys=n_sys, alpha=alpha, gamma=0.01, strict=True)
            record("max_wrex_aci", al_aci, thr_aci)
            al_laci, thr_laci = calibrate_system_aci(sc["max_lrex"], n_sys=n_sys, alpha=alpha, gamma=0.01, strict=True)
            record("max_lrex_aci", al_laci, thr_laci)

        summary = {}
        for m in methods:
            d = per_method[m]
            med_t = float(np.nanmedian(d["med_thr"])) if not np.all(np.isnan(d["med_thr"])) else None
            summary[m] = {
                "far_mean": round(float(np.mean(d["far"])), 4),
                "far_std": round(float(np.std(d["far"])), 4),
                "rec_k1_mean": round(float(np.mean(d["rec_k1"])), 4),
                "rec_k5_mean": round(float(np.mean(d["rec_k5"])), 4),
                "med_threshold": round(med_t, 4) if med_t is not None else None,
            }
        out[scenario_name] = summary
    return out


def main() -> None:
    t0 = time.perf_counter()
    print("Running T1 (Bonferroni step vs ramp)...", flush=True)
    t1 = exp_t1_bonferroni()
    print("Running T2 (Combiners + flat-channel anti-cancellation)...", flush=True)
    t2 = exp_t2_combiners_and_flat_channels()
    print("Running T3 (Discrete Max-Rank ceiling saturation)...", flush=True)
    t3 = exp_t3_maxrank_ceiling()
    print("Running T4 (SMD-like synthetic stress-test, 5 seeds)...", flush=True)
    t4 = exp_t4_smd_like_stress_test()

    payload = {
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "T1_bonferroni": t1,
        "T2_combiners_flat": t2,
        "T3_maxrank_ceiling": t3,
        "T4_smd_like_stress": t4,
    }
    OUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"DONE in {payload['elapsed_seconds']}s -> {OUT_PATH}")
    print("\n=== T4 Summary (glitch_flat_p005) ===")
    for m, vals in t4["glitch_flat_p005"].items():
        print(f"  {m:16s} | FAR={vals['far_mean']:.4f} | k1={vals['rec_k1_mean']:.4f} | k5={vals['rec_k5_mean']:.4f} | thr={vals['med_threshold']}")


if __name__ == "__main__":
    main()
