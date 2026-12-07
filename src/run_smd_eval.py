"""Evaluate all multivariate conformal aggregation methods across all 28 SMD server machines.

Reads pre-cached strictly causal quantile forecasts from forecast_cache/<backbone>/<machine>.npz
and computes machine-level and macro-averaged metrics (FAR, unadjusted Point-F1, Event-Recall,
Event-Precision, Event-F1, ceiling-saturation rate, and residual effective dimensionality).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.aggregators import (
    calibrate_system_aci,
    calibrate_system_gated_oc,
    calibrate_system_oc,
    causal_channel_stats,
    compute_cqr_scores,
    compute_system_scores_and_analytic_alarms,
    evaluate_predictions,
)

from src.paths import CACHE_ROOT, RES_ROOT

RES_ROOT.mkdir(parents=True, exist_ok=True)


def residual_effective_dim(scores: np.ndarray, y_label: np.ndarray) -> Dict[str, float]:
    norm_s = scores[y_label == 0]
    if len(norm_s) < 50:
        return {"n_active_resid": 0, "resid_d_eff": 0.0, "resid_mean_abs_corr": 0.0}
    stds = np.std(norm_s, axis=0)
    active = stds > 1e-10
    n_act = int(np.sum(active))
    if n_act < 2:
        return {"n_active_resid": n_act, "resid_d_eff": float(n_act), "resid_mean_abs_corr": 0.0}
    corr = np.corrcoef(norm_s[:, active], rowvar=False)
    corr = np.nan_to_num(corr, nan=0.0)
    abs_off = np.abs(corr[np.triu_indices(n_act, k=1)])
    eigvals = np.maximum(np.linalg.eigvalsh(corr), 0.0)
    d_eff = float((eigvals.sum() ** 2) / (np.sum(eigvals ** 2) + 1e-12))
    return {
        "n_active_resid": n_act,
        "resid_d_eff": round(d_eff, 2),
        "resid_mean_abs_corr": round(float(np.mean(abs_off)), 4),
    }


def eval_one_machine(
    npz_path: Path,
    n_ch: int = 200,
    n_sys: int = 200,
    alpha: float = 0.05,
    score_mode: str = "cqr_signed",
    kappa: float = 0.10,
    tau: float = 3.0,
    top_k: int = 3,
    aci_gamma: float = 0.01,
    unit_scale: np.ndarray | None = None,
) -> Dict:
    d = np.load(npz_path)
    y_true = d["y_true"].astype(np.float64)
    y_label = d["y_label"]
    q10, q50, q90 = d["q10"].astype(np.float64), d["q50"].astype(np.float64), d["q90"].astype(np.float64)
    if unit_scale is not None:
        y_true = y_true * unit_scale
        q10 = q10 * unit_scale
        q50 = q50 * unit_scale
        q90 = q90 * unit_scale

    scores = compute_cqr_scores(y_true, q10, q50, q90, mode=score_mode)
    pred_width = np.maximum(0.0, q90 - q10)
    diag_corr = residual_effective_dim(scores, y_label)

    stats = causal_channel_stats(scores, n_ch=n_ch, beta=0.10, seed=20261207, pred_width=pred_width)
    an, sc = compute_system_scores_and_analytic_alarms(
        stats, n_ch=n_ch, alpha=alpha, kappa=kappa, tau=tau, top_k=top_k, lse_beta=2.0
    )

    y_eval = y_label[n_ch + n_sys :]
    norm_mask = y_eval == 0
    ceil_val = math.log(n_ch + 1.0)
    max_rank_eval = sc["max_rank"][n_sys:]
    p_ceil_emp = float(np.mean(max_rank_eval[norm_mask] >= ceil_val - 1e-12)) if np.any(norm_mask) else 0.0

    metrics: Dict[str, Dict[str, float]] = {}

    # Group A: Analytic marginal p-value combiners
    for name in ("bonf_det", "bonf_rand", "fisher", "cct_raw", "cct_clip", "cct_midflat", "hmp"):
        metrics[name] = evaluate_predictions(y_eval, an[name][n_sys:])

    # Group B & C: System-level OC
    oc_names = [
        ("max_raw_oc", "max_raw", True),
        ("l2_raw_oc", "l2_raw", True),
        ("mean_raw_oc", "mean_raw", True),
        ("max_robustz_oc", "max_robustz", True),
        ("topk_robustz_oc", "topk_robustz", True),
        ("sys_fisher_oc", "sys_fisher", True),
        ("sys_cct_mid_oc", "sys_cct_mid", True),
        ("max_rank_strict_oc", "max_rank", True),
        ("max_rank_nonstr_oc", "max_rank", False),
        ("topk_rank_oc", "topk_rank", True),
        ("max_rex_eps_oc", "max_rex_eps", True),
        ("max_wrex_oc", "max_wrex", True),
        ("topk_wrex_oc", "topk_wrex", True),
        ("max_lrex_oc", "max_lrex", True),
        ("topk_lrex_oc", "topk_lrex", True),
        ("lse_wrex_oc", "lse_wrex", True),
    ]
    p_sat_emp = 0.0
    thr_diag = {}
    for out_name, sc_key, strict in oc_names:
        al, thr = calibrate_system_oc(sc[sc_key], n_sys=n_sys, alpha=alpha, strict=strict)
        m = evaluate_predictions(y_eval, al)
        m["med_threshold"] = float(np.median(thr))
        metrics[out_name] = m
        if out_name == "max_rank_strict_oc":
            p_sat_emp = float(np.mean(thr[norm_mask] >= ceil_val - 1e-12)) if np.any(norm_mask) else 0.0
        if out_name in ("max_rex_eps_oc", "max_wrex_oc", "max_rank_strict_oc"):
            thr_diag[out_name + "_med_thr"] = float(np.median(thr))
            thr_diag[out_name + "_p95_thr"] = float(np.percentile(thr, 95))

    # System-level ACI for Max-WREx, TopK-WREx, Max-Raw, and Max-Rank
    for out_name, sc_key in (
        ("max_wrex_aci", "max_wrex"),
        ("topk_wrex_aci", "topk_wrex"),
        ("max_lrex_aci", "max_lrex"),
        ("topk_lrex_aci", "topk_lrex"),
        ("lse_wrex_aci", "lse_wrex"),
        ("max_raw_aci", "max_raw"),
    ):
        al, thr = calibrate_system_aci(sc[sc_key], n_sys=n_sys, alpha=alpha, gamma=aci_gamma, strict=True)
        m = evaluate_predictions(y_eval, al)
        m["med_threshold"] = float(np.median(thr[np.isfinite(thr)])) if np.any(np.isfinite(thr)) else float("inf")
        metrics[out_name] = m

    # Alarm-gated OC ablation on Max-WREx
    al_g, thr_g = calibrate_system_gated_oc(sc["max_wrex"], n_sys=n_sys, alpha=alpha, strict=True)
    mg = evaluate_predictions(y_eval, al_g)
    mg["med_threshold"] = float(np.median(thr_g))
    metrics["max_wrex_gated_oc"] = mg

    return {
        "machine": npz_path.stem,
        "T_eval": int(len(y_eval)),
        "n_events": int(metrics["max_wrex_oc"]["n_events"]),
        "p_ceil_emp": round(p_ceil_emp, 5),
        "p_sat_emp": round(p_sat_emp, 5),
        "mean_flat_frac": round(float(np.mean(stats["is_flat"])), 4),
        **diag_corr,
        **thr_diag,
        "metrics": metrics,
    }


def aggregate_across_machines(machine_rows: List[Dict]) -> Dict:
    method_names = list(machine_rows[0]["metrics"].keys())
    summary = {}
    for m in method_names:
        fars = np.array([r["metrics"][m]["far"] for r in machine_rows], dtype=np.float64)
        pf1s = np.array([r["metrics"][m]["point_f1"] for r in machine_rows], dtype=np.float64)
        precs = np.array([r["metrics"][m]["point_recall"] for r in machine_rows], dtype=np.float64)
        erec = np.array([r["metrics"][m]["event_recall"] for r in machine_rows], dtype=np.float64)
        eprec = np.array([r["metrics"][m]["event_precision"] for r in machine_rows], dtype=np.float64)
        ef1 = np.array([r["metrics"][m]["event_f1"] for r in machine_rows], dtype=np.float64)
        n_al = np.array([r["metrics"][m]["n_alarms"] for r in machine_rows], dtype=np.float64)
        zero_alarm_machines = int(np.sum(n_al == 0))
        summary[m] = {
            "far_mean": round(float(np.mean(fars)), 5),
            "far_sd": round(float(np.std(fars, ddof=1)), 5),
            "far_median": round(float(np.median(fars)), 5),
            "point_recall_mean": round(float(np.mean(precs)), 5),
            "point_f1_mean": round(float(np.mean(pf1s)), 5),
            "event_recall_mean": round(float(np.mean(erec)), 5),
            "event_precision_mean": round(float(np.mean(eprec)), 5),
            "event_f1_mean": round(float(np.mean(ef1)), 5),
            "event_f1_sd": round(float(np.std(ef1, ddof=1)), 5),
            "zero_alarm_machines": zero_alarm_machines,
        }
    return summary


def run_eval(
    backbone: str,
    n_ch: int = 200,
    n_sys: int = 200,
    alpha: float = 0.05,
    score_mode: str = "cqr_signed",
    tag: str = "",
    hetero_units: bool = False,
) -> Path:
    suffix = f"_{tag}" if tag else ""
    out_path = RES_ROOT / f"smd_{backbone}_N{n_ch}_S{n_sys}_a{int(round(alpha*1000)):03d}_{score_mode}{suffix}.json"
    if out_path.exists():
        print(f"[{backbone}] SKIP (cached {out_path.name})", flush=True)
        return out_path
    t0 = time.perf_counter()
    bb_dir = CACHE_ROOT / backbone
    files = sorted(bb_dir.glob("machine-*.npz"))
    assert len(files) == 28, f"Expected 28 cached machines in {bb_dir}, found {len(files)}"

    rows = []
    for idx, f in enumerate(files, 1):
        u_scale = None
        if hetero_units:
            # Deterministic per-machine physical-unit scaling across 6 orders of magnitude (10^-2 to 10^4)
            rng_u = np.random.default_rng(20261207 + idx)
            u_scale = (10.0 ** rng_u.uniform(-2.0, 4.0, size=(1, 38))).astype(np.float64)
        rows.append(
            eval_one_machine(
                f, n_ch=n_ch, n_sys=n_sys, alpha=alpha, score_mode=score_mode, unit_scale=u_scale
            )
        )

    summary = aggregate_across_machines(rows)
    diagnostics = {
        "mean_p_ceil_emp": round(float(np.mean([r["p_ceil_emp"] for r in rows])), 5),
        "mean_p_sat_emp": round(float(np.mean([r["p_sat_emp"] for r in rows])), 5),
        "machines_saturated_ge_50pct": int(sum(1 for r in rows if r["p_sat_emp"] >= 0.5)),
        "mean_resid_d_eff": round(float(np.mean([r["resid_d_eff"] for r in rows])), 2),
        "mean_resid_abs_corr": round(float(np.mean([r["resid_mean_abs_corr"] for r in rows])), 4),
        "mean_flat_frac": round(float(np.mean([r["mean_flat_frac"] for r in rows])), 4),
        "median_max_rex_eps_thr": round(float(np.median([r["max_rex_eps_oc_med_thr"] for r in rows])), 3),
        "max_max_rex_eps_thr": round(float(np.max([r["max_rex_eps_oc_med_thr"] for r in rows])), 3),
        "median_max_rex_eps_p95_thr": round(float(np.median([r["max_rex_eps_oc_p95_thr"] for r in rows])), 3),
        "max_max_rex_eps_p95_thr": round(float(np.max([r["max_rex_eps_oc_p95_thr"] for r in rows])), 3),
        "median_max_wrex_thr": round(float(np.median([r["max_wrex_oc_med_thr"] for r in rows])), 3),
        "median_max_wrex_p95_thr": round(float(np.median([r["max_wrex_oc_p95_thr"] for r in rows])), 3),
        "max_max_wrex_p95_thr": round(float(np.max([r["max_wrex_oc_p95_thr"] for r in rows])), 3),
        "total_eval_events": int(sum(r["n_events"] for r in rows)),
        "total_eval_timesteps": int(sum(r["T_eval"] for r in rows)),
    }

    payload = {
        "backbone": backbone,
        "n_ch": n_ch,
        "n_sys": n_sys,
        "alpha": alpha,
        "score_mode": score_mode,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "diagnostics": diagnostics,
        "summary": summary,
        "machines": rows,
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[{backbone}] N={n_ch} alpha={alpha} mode={score_mode} DONE in {payload['elapsed_seconds']}s -> {out_path.name}")
    print("  Diag:", json.dumps(diagnostics))
    for m in [
        "bonf_det", "bonf_rand", "fisher", "cct_raw", "cct_clip", "cct_midflat", "hmp",
        "max_raw_oc", "l2_raw_oc", "mean_raw_oc", "max_robustz_oc",
        "max_rank_strict_oc", "max_rank_nonstr_oc", "topk_rank_oc",
        "max_rex_eps_oc", "max_wrex_oc", "topk_wrex_oc", "max_lrex_oc", "topk_lrex_oc", "lse_wrex_oc", "max_wrex_aci", "max_lrex_aci", "topk_lrex_aci",
    ]:
        s = summary[m]
        print(
            f"  {m:19s} | FAR={s['far_mean']:.4f} | PtF1={s['point_f1_mean']:.4f} | "
            f"EvRec={s['event_recall_mean']:.4f} | EvF1={s['event_f1_mean']:.4f} | 0-al={s['zero_alarm_machines']}"
        )
    return out_path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", required=True)
    ap.add_argument("--n-ch", type=int, default=200)
    ap.add_argument("--n-sys", type=int, default=200)
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--score-mode", default="cqr_signed")
    ap.add_argument("--tag", default="")
    ap.add_argument("--hetero-units", action="store_true")
    args = ap.parse_args()
    run_eval(
        args.backbone,
        n_ch=args.n_ch,
        n_sys=args.n_sys,
        alpha=args.alpha,
        score_mode=args.score_mode,
        tag=args.tag,
        hetero_units=args.hetero_units,
    )


if __name__ == "__main__":
    main()
