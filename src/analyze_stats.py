"""Paired statistical analysis (Wilcoxon + Holm-Bonferroni + paired bootstrap 95% CIs)
and automated LaTeX table + claims_registry.json builder.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
from scipy.stats import wilcoxon

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.paths import PAPER_ROOT, RES_ROOT

PAPER_ROOT.mkdir(parents=True, exist_ok=True)


def paired_stats(a: np.ndarray, b: np.ndarray, n_boot: int = 10000, seed: int = 20261207) -> Dict[str, float]:
    """Compute paired difference (a - b), 95% bootstrap CI, and two-sided Wilcoxon p-value."""
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    n = len(diff)
    mean_d = float(np.mean(diff))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = np.mean(diff[idx], axis=1)
    ci_lo, ci_hi = float(np.percentile(boot_means, 2.5)), float(np.percentile(boot_means, 97.5))
    if np.all(np.abs(diff) < 1e-15):
        p_val = 1.0
    else:
        try:
            _, p_val = wilcoxon(diff, alternative="two-sided", zero_method="wilcox")
            p_val = float(p_val)
        except ValueError:
            p_val = 1.0
    return {
        "mean_diff": round(mean_d, 5),
        "ci95_lo": round(ci_lo, 5),
        "ci95_hi": round(ci_hi, 5),
        "p_wilcoxon": p_val,
        "wins_a": int(np.sum(diff > 1e-12)),
        "ties": int(np.sum(np.abs(diff) <= 1e-12)),
        "wins_b": int(np.sum(diff < -1e-12)),
        "n_effective": int(n - np.sum(np.abs(diff) <= 1e-12)),
    }


def holm_adjust(pvals: List[float]) -> List[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=np.float64)
    prev = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * pvals[idx])
        val = max(val, prev)
        adj[idx] = val
        prev = val
    return [float(x) for x in adj]


def load_json(name: str) -> Dict:
    p = RES_ROOT / name
    return json.loads(p.read_text(encoding="utf-8"))


def vec(data: Dict, method: str, metric: str) -> np.ndarray:
    return np.array([m["metrics"][method][metric] for m in data["machines"]], dtype=np.float64)


def fmt_p(p: float) -> str:
    if p < 1e-4:
        return r"$<10^{-4}$"
    if p < 1e-3:
        return r"$<10^{-3}$"
    return f"{p:.4f}"


def main() -> None:
    theory = load_json("theory_verification.json")
    smd_profile = load_json("smd_profile.json")

    # Discover available v2 primary evaluations
    bb_order = [
        ("chronos_bolt_tiny", "Chronos-Bolt-Tiny (9M)"),
        ("chronos_bolt_small", "Chronos-Bolt-Small (48M)"),
        ("chronos_2_uni", "Chronos-2 Uni (120M)"),
        ("chronos_2_mv", "Chronos-2 MV-Group (120M)"),
        ("moirai_small", "Moirai-1.1-R-Small (14M)"),
        ("timesfm_25", "TimesFM-2.5 (200M)"),
        ("local_ar1", "Local AR(1)"),
        ("robust_z", "Robust Z/MAD"),
    ]
    primary_files = {}
    hetero_files = {}
    for slug, label in bb_order:
        p = RES_ROOT / f"smd_{slug}_N200_S200_a050_cqr_signed_v2.json"
        if p.exists():
            primary_files[slug] = (label, json.loads(p.read_text(encoding="utf-8")))
        ph = RES_ROOT / f"smd_{slug}_N200_S200_a050_cqr_signed_hetero.json"
        if ph.exists():
            hetero_files[slug] = (label, json.loads(ph.read_text(encoding="utf-8")))

    assert "chronos_bolt_small" in primary_files, "Missing chronos_bolt_small v2 primary results!"
    cbs = primary_files["chronos_bolt_small"][1]
    cbs_h = hetero_files["chronos_bolt_small"][1]

    # Paired comparisons on primary Chronos-Bolt-Small (n=28 machines)
    comparisons = [
        ("max_wrex_oc_vs_bonf_det_evrec", vec(cbs, "max_wrex_oc", "event_recall"), vec(cbs, "bonf_det", "event_recall")),
        ("max_wrex_oc_vs_max_rank_strict_evrec", vec(cbs, "max_wrex_oc", "event_recall"), vec(cbs, "max_rank_strict_oc", "event_recall")),
        ("max_lrex_oc_vs_max_rank_strict_evrec", vec(cbs, "max_lrex_oc", "event_recall"), vec(cbs, "max_rank_strict_oc", "event_recall")),
        ("fisher_vs_max_wrex_oc_far", vec(cbs, "fisher", "far"), vec(cbs, "max_wrex_oc", "far")),
        ("max_rank_nonstr_vs_max_wrex_oc_far", vec(cbs, "max_rank_nonstr_oc", "far"), vec(cbs, "max_wrex_oc", "far")),
        ("max_wrex_aci_vs_max_wrex_oc_far_err", np.abs(vec(cbs, "max_wrex_aci", "far") - 0.05), np.abs(vec(cbs, "max_wrex_oc", "far") - 0.05)),
        ("max_wrex_oc_vs_max_raw_oc_hetero_evrec", vec(cbs_h, "max_wrex_oc", "event_recall"), vec(cbs_h, "max_raw_oc", "event_recall")),
        ("max_lrex_oc_vs_max_raw_oc_hetero_ptf1", vec(cbs_h, "max_lrex_oc", "point_f1"), vec(cbs_h, "max_raw_oc", "point_f1")),
        ("max_lrex_oc_vs_l2_raw_oc_hetero_evrec", vec(cbs_h, "max_lrex_oc", "event_recall"), vec(cbs_h, "l2_raw_oc", "event_recall")),
        ("max_wrex_oc_vs_max_rex_eps_oc_evrec", vec(cbs, "max_wrex_oc", "event_recall"), vec(cbs, "max_rex_eps_oc", "event_recall")),
        ("max_raw_oc_native_vs_hetero_evrec", vec(cbs, "max_raw_oc", "event_recall"), vec(cbs_h, "max_raw_oc", "event_recall")),
        ("max_raw_oc_native_vs_hetero_ptf1", vec(cbs, "max_raw_oc", "point_f1"), vec(cbs_h, "max_raw_oc", "point_f1")),
    ]
    if "chronos_2_uni" in primary_files and "chronos_2_mv" in primary_files:
        c2u = primary_files["chronos_2_uni"][1]
        c2m = primary_files["chronos_2_mv"][1]
        comparisons.extend([
            ("c2_mv_vs_uni_max_wrex_ptf1", vec(c2m, "max_wrex_oc", "point_f1"), vec(c2u, "max_wrex_oc", "point_f1")),
            ("c2_mv_vs_uni_max_lrex_evf1", vec(c2m, "max_lrex_oc", "event_f1"), vec(c2u, "max_lrex_oc", "event_f1")),
            ("c2_mv_vs_uni_resid_deff", np.array([m["resid_d_eff"] for m in c2m["machines"]]), np.array([m["resid_d_eff"] for m in c2u["machines"]])),
        ])

    # Drop exact-duplicate comparisons (identical per-machine vectors) so they do not inflate the Holm family
    dedup = []
    seen = []
    for k, a, b in comparisons:
        if any(np.allclose(a, a2, atol=1e-12) and np.allclose(b, b2, atol=1e-12) for a2, b2 in seen):
            print(f"[stats] dropping exact-duplicate comparison: {k}")
            continue
        seen.append((a, b))
        dedup.append((k, a, b))
    comparisons = dedup

    paired_results = {}
    raw_p = []
    keys = []
    for k, a, b in comparisons:
        st = paired_stats(a, b)
        paired_results[k] = st
        raw_p.append(st["p_wilcoxon"])
        keys.append(k)
    adj_p = holm_adjust(raw_p)
    for k, ap in zip(keys, adj_p):
        paired_results[k]["p_holm"] = ap

    # Load window sweep, alpha=0.01, score ablations, and H1 sensitivity
    sweep = {}
    for n_ch in (50, 100, 200, 400, 800):
        p = RES_ROOT / f"smd_chronos_bolt_small_N{n_ch}_S200_a050_cqr_signed_v2.json"
        if p.exists():
            sweep[str(n_ch)] = json.loads(p.read_text(encoding="utf-8"))

    a01_p = RES_ROOT / "smd_chronos_bolt_small_N200_S200_a010_cqr_signed_v2.json"
    a01 = json.loads(a01_p.read_text(encoding="utf-8")) if a01_p.exists() else None
    abs_p = RES_ROOT / "smd_chronos_bolt_small_N200_S200_a050_abs_err_v2.json"
    abs_res = json.loads(abs_p.read_text(encoding="utf-8")) if abs_p.exists() else None
    hinge_p = RES_ROOT / "smd_chronos_bolt_small_N200_S200_a050_cqr_hinge_v2.json"
    hinge_res = json.loads(hinge_p.read_text(encoding="utf-8")) if hinge_p.exists() else None
    h1_p = RES_ROOT / "h1_vs_h32_sensitivity.json"
    h1_res = json.loads(h1_p.read_text(encoding="utf-8")) if h1_p.exists() else None

    # Micro-pooled (event-level) recall: weights machines by event count instead of macro-averaging
    def micro_pooled(data: Dict, method: str) -> float:
        hits = sum(m["metrics"][method]["event_recall"] * m["metrics"][method]["n_events"] for m in data["machines"])
        tot = sum(m["metrics"][method]["n_events"] for m in data["machines"])
        return round(hits / tot, 5) if tot > 0 else 0.0

    micro = {
        "native": {slug: {m: micro_pooled(d, m) for m in ("max_wrex_oc", "max_lrex_oc", "max_raw_oc", "max_robustz_oc", "max_wrex_aci", "bonf_det", "hmp")}
                  for slug, (_, d) in primary_files.items()},
        "hetero": {slug: {m: micro_pooled(d, m) for m in ("max_wrex_oc", "max_lrex_oc", "max_raw_oc", "max_robustz_oc", "max_wrex_aci")}
                  for slug, (_, d) in hetero_files.items()},
    }

    # Scale-invariance audit: per-machine native vs heterogeneous-unit differences
    invariance = {}
    for slug in primary_files:
        if slug not in hetero_files:
            continue
        dn = primary_files[slug][1]
        dh = hetero_files[slug][1]
        entry = {}
        for m in ("max_wrex_oc", "max_lrex_oc", "max_robustz_oc", "topk_wrex_oc", "lse_wrex_oc", "max_raw_oc", "l2_raw_oc", "mean_raw_oc", "max_rex_eps_oc"):
            dfar = [abs(a["metrics"][m]["far"] - b["metrics"][m]["far"]) for a, b in zip(dn["machines"], dh["machines"])]
            drec = [abs(a["metrics"][m]["event_recall"] - b["metrics"][m]["event_recall"]) for a, b in zip(dn["machines"], dh["machines"])]
            dal = [abs(a["metrics"][m]["n_alarms"] - b["metrics"][m]["n_alarms"]) for a, b in zip(dn["machines"], dh["machines"])]
            entry[m] = {
                "max_abs_dFAR": float(max(dfar)),
                "max_abs_dEvRec": float(max(drec)),
                "max_abs_dAlarms": int(max(dal)),
                "machines_with_any_alarm_diff": int(sum(1 for x in dal if x > 0)),
            }
        entry["mean_flat_frac"] = dn["diagnostics"].get("mean_flat_frac")
        invariance[slug] = entry

    stats_summary = {
        "micro_pooled_event_recall": micro,
        "scale_invariance_audit": invariance,
        "n_backbones_primary": len(primary_files),
        "backbones_primary": list(primary_files.keys()),
        "backbones_hetero": list(hetero_files.keys()),
        "smd_profile_summary": {k: v for k, v in smd_profile.items() if k != "machines"},
        "paired_tests": paired_results,
        "primary_diagnostics": {k: v[1]["diagnostics"] for k, v in primary_files.items()},
        "primary_summaries": {k: v[1]["summary"] for k, v in primary_files.items()},
        "hetero_summaries": {k: v[1]["summary"] for k, v in hetero_files.items()},
        "window_sweep_diag": {k: v["diagnostics"] for k, v in sweep.items()},
        "window_sweep_summary": {k: v["summary"] for k, v in sweep.items()},
        "alpha01_summary": a01["summary"] if a01 else None,
        "alpha01_diag": a01["diagnostics"] if a01 else None,
        "abs_err_summary": abs_res["summary"] if abs_res else None,
        "cqr_hinge_summary": hinge_res["summary"] if hinge_res else None,
        "cqr_hinge_diag": hinge_res["diagnostics"] if hinge_res else None,
        "h1_vs_h32_summary": h1_res["summary"] if h1_res else None,
    }
    (RES_ROOT / "stats_summary.json").write_text(json.dumps(stats_summary, indent=2), encoding="utf-8")

    # Build LaTeX tables directly from verified JSON numbers (zero manual transcription!)
    tex_blocks = []

    # Table 1: Primary 28-machine SMD comparison on Chronos-Bolt-Small (Native [0,1] vs Heterogeneous Units)
    method_labels = [
        ("bonf_det", r"\texttt{Bonf-Det} (Analytic)"),
        ("bonf_rand", r"\texttt{Bonf-Rand} (Analytic)"),
        ("fisher", r"\texttt{Fisher} ($\chi^2_{2D}$)"),
        ("cct_raw", r"\texttt{CCT-Raw} (Analytic)"),
        ("cct_clip", r"\texttt{CCT-Clip} (Analytic)"),
        ("cct_midflat", r"\texttt{CCT-MidFlat} (Analytic)"),
        ("hmp", r"\texttt{HMP}"),
        ("max_raw_oc", r"\texttt{Max-Raw + OC}"),
        ("l2_raw_oc", r"\texttt{L2-Raw + OC}"),
        ("mean_raw_oc", r"\texttt{Mean-Raw + OC}"),
        ("max_robustz_oc", r"\texttt{Max-RobustZ + OC}"),
        ("max_rank_strict_oc", r"\texttt{Max-Rank (strict) + OC}"),
        ("max_rank_nonstr_oc", r"\texttt{Max-Rank (non-str.) + OC}"),
        ("topk_rank_oc", r"\texttt{Top-$3$-Rank + OC}"),
        ("max_rex_eps_oc", r"\texttt{Max-REx ($\epsilon$-floor) + OC}"),
        ("max_wrex_oc", r"\textbf{\texttt{Max-WREx + OC}}"),
        ("max_lrex_oc", r"\textbf{\texttt{Max-LREx + OC}}"),
        ("topk_lrex_oc", r"\textbf{\texttt{Top-$3$-LREx + OC}}"),
        ("lse_wrex_oc", r"\texttt{LSE-WREx + OC}"),
        ("max_wrex_aci", r"\textbf{\texttt{Max-WREx + ACI}}"),
        ("max_lrex_aci", r"\textbf{\texttt{Max-LREx + ACI}}"),
    ]
    rows_t1 = []
    for idx, (m, lbl) in enumerate(method_labels):
        if idx in (7, 11):
            rows_t1.append(r"\midrule")
        s1 = cbs["summary"][m]
        s2 = cbs_h["summary"][m]
        rows_t1.append(
            f"{lbl} & {s1['far_mean']:.4f} & {s1['point_f1_mean']:.4f} & {s1['event_recall_mean']:.4f} & {s1['event_f1_mean']:.4f} & "
            f"{s2['far_mean']:.4f} & {s2['point_f1_mean']:.4f} & {s2['event_recall_mean']:.4f} & {s2['event_f1_mean']:.4f} \\\\"
        )

    tab1 = (
        r"\begin{snwidetable}[!t]" + "\n"
        r"\caption{Full 28-machine SMD benchmark (\texttt{Chronos-Bolt-Small}, $D=38$, $N_{\mathrm{ch}}=N_{\mathrm{sys}}=200$, $\alpha=0.05$, 689{,}600 evaluated timestamps, 322 events) under native $[0,1]$ normalization versus heterogeneous physical-unit scaling ($10^{u_d}$, $u_d \sim \mathrm{Uniform}[-2,4]$). All metrics are unadjusted (no point-adjustment).}" + "\n"
        r"\label{tab:primary_smd}" + "\n"
        r"\begin{adjustbox}{max width=\textwidth}" + "\n"
        r"\begin{tabular}{@{}lcccc|cccc@{}}" + "\n"
        r"\toprule" + "\n"
        r" & \multicolumn{4}{c|}{\textbf{Native $[0,1]$ SMD}} & \multicolumn{4}{c}{\textbf{Heterogeneous-Unit SMD ($10^{[-2,4]}$)}} \\" + "\n"
        r"\textbf{Method} & \textbf{FAR} & \textbf{Pt-F1} & \textbf{Ev-Rec} & \textbf{Ev-F1} & \textbf{FAR} & \textbf{Pt-F1} & \textbf{Ev-Rec} & \textbf{Ev-F1} \\" + "\n"
        r"\midrule" + "\n"
        + "\n".join(rows_t1) + "\n"
        r"\bottomrule" + "\n"
        r"\end{tabular}" + "\n"
        r"\end{adjustbox}" + "\n"
        r"\end{snwidetable}"
    )
    tex_blocks.append(tab1)

    # Table 2: Multi-backbone cross-architecture comparison (Heterogeneous-Unit & Native diagnostics)
    rows_t2 = []
    for slug, label in bb_order:
        if slug not in primary_files:
            continue
        d_nat = primary_files[slug][1]
        diag = d_nat["diagnostics"]
        s = d_nat["summary"]
        sh = hetero_files[slug][1]["summary"] if slug in hetero_files else None
        raw_h_rec = f"{sh['max_raw_oc']['event_recall_mean']:.4f}" if sh else "---"
        lrex_h_rec = f"{sh['max_lrex_oc']['event_recall_mean']:.4f}" if sh else "---"
        rows_t2.append(
            f"{label} & {diag['mean_resid_d_eff']:.2f} & {diag['mean_p_sat_emp']:.3f} & "
            f"{s['fisher']['far_mean']:.3f} & {s['max_rank_strict_oc']['event_recall_mean']:.3f} & "
            f"{s['max_wrex_aci']['far_mean']:.4f} & {s['max_lrex_oc']['event_recall_mean']:.4f} & "
            f"{raw_h_rec} & {lrex_h_rec} \\\\"
        )
    tab2 = (
        r"\begin{snwidetable}[!t]" + "\n"
        r"\caption{Cross-architecture validation across all 28 SMD machines ($N_{\mathrm{ch}}=N_{\mathrm{sys}}=200$, $\alpha=0.05$). Across every TSFM family and classical baseline, naive \texttt{Fisher} inflates FAR, \texttt{Max-Rank (strict)} saturates ($P_{\mathrm{sat}}$) and collapses recall, \texttt{Max-Raw} degrades under heterogeneous physical units, whereas \texttt{Max-WREx}/\texttt{Max-LREx} preserve calibrated FAR and high event recall uniformly.}" + "\n"
        r"\label{tab:cross_backbone}" + "\n"
        r"\begin{adjustbox}{max width=\textwidth}" + "\n"
        r"\begin{tabular}{@{}lcccccccc@{}}" + "\n"
        r"\toprule" + "\n"
        r"\textbf{Forecaster} & \textbf{$D_{\mathrm{eff}}^{\mathrm{res}}$} & \textbf{$P_{\mathrm{sat}}$} & \multicolumn{2}{c}{\textbf{Native: failure modes}} & \multicolumn{2}{c}{\textbf{Native: proposed}} & \multicolumn{2}{c}{\textbf{Hetero.\ units: Ev-Rec}} \\" + "\n"
        r" & & & \textbf{Fisher FAR} & \textbf{MaxRank-S} & \textbf{WREx-ACI FAR} & \textbf{LREx-OC} & \textbf{Raw-OC} & \textbf{LREx-OC} \\" + "\n"
        r"\cmidrule(lr){4-5} \cmidrule(lr){6-7} \cmidrule(lr){8-9}" + "\n"
        r"\midrule" + "\n"
        + "\n".join(rows_t2) + "\n"
        r"\bottomrule" + "\n"
        r"\end{tabular}" + "\n"
        r"\end{adjustbox}" + "\n"
        r"\end{snwidetable}"
    )
    tex_blocks.append(tab2)

    # Table 3: Window-size phase transition (N_ch in {50, 100, 200, 400, 800}) + alpha=0.01 + Score ablations
    rows_t3 = []
    for n_str in ("50", "100", "200", "400", "800"):
        if n_str not in sweep:
            continue
        w = sweep[n_str]
        s = w["summary"]
        dg = w["diagnostics"]
        rows_t3.append(
            f"$N_{{\\mathrm{{ch}}}}={n_str}$ ($\\alpha=0.05$) & {dg['mean_p_sat_emp']:.3f} & "
            f"{s['bonf_det']['event_recall_mean']:.4f} & {s['hmp']['event_recall_mean']:.4f} & "
            f"{s['max_rank_strict_oc']['event_recall_mean']:.4f} & {s['max_rank_nonstr_oc']['far_mean']:.4f} & "
            f"{s['max_lrex_oc']['far_mean']:.4f} & {s['max_lrex_oc']['event_recall_mean']:.4f} & "
            f"{s['max_wrex_aci']['far_mean']:.4f} \\\\"
        )
    if a01:
        s = a01["summary"]; dg = a01["diagnostics"]
        rows_t3.append(r"\midrule")
        rows_t3.append(
            f"$N_{{\\mathrm{{ch}}}}=200$ ($\\alpha=0.01$) & {dg['mean_p_sat_emp']:.3f} & "
            f"{s['bonf_det']['event_recall_mean']:.4f} & {s['hmp']['event_recall_mean']:.4f} & "
            f"{s['max_rank_strict_oc']['event_recall_mean']:.4f} & {s['max_rank_nonstr_oc']['far_mean']:.4f} & "
            f"{s['max_lrex_oc']['far_mean']:.4f} & {s['max_lrex_oc']['event_recall_mean']:.4f} & "
            f"{s['max_wrex_aci']['far_mean']:.4f} \\\\"
        )
    if hinge_res:
        s = hinge_res["summary"]; dg = hinge_res["diagnostics"]
        rows_t3.append(
            f"CQR-Hinge ($N=200$, $\\alpha=0.05$) & {dg['mean_p_sat_emp']:.3f} & "
            f"{s['bonf_det']['event_recall_mean']:.4f} & {s['hmp']['event_recall_mean']:.4f} & "
            f"{s['max_rank_strict_oc']['event_recall_mean']:.4f} & {s['max_rank_nonstr_oc']['far_mean']:.4f} & "
            f"{s['max_lrex_oc']['far_mean']:.4f} & {s['max_lrex_oc']['event_recall_mean']:.4f} & "
            f"{s['max_wrex_aci']['far_mean']:.4f} \\\\"
        )
    if abs_res:
        s = abs_res["summary"]; dg = abs_res["diagnostics"]
        rows_t3.append(
            f"Abs-Err $|y-\\hat{{q}}_{{0.5}}|$ ($N=200$) & {dg['mean_p_sat_emp']:.3f} & "
            f"{s['bonf_det']['event_recall_mean']:.4f} & {s['hmp']['event_recall_mean']:.4f} & "
            f"{s['max_rank_strict_oc']['event_recall_mean']:.4f} & {s['max_rank_nonstr_oc']['far_mean']:.4f} & "
            f"{s['max_lrex_oc']['far_mean']:.4f} & {s['max_lrex_oc']['event_recall_mean']:.4f} & "
            f"{s['max_wrex_aci']['far_mean']:.4f} \\\\"
        )
    tab3 = (
        r"\begin{snwidetable}[!t]" + "\n"
        r"\caption{Window-size phase transition ($N_{\mathrm{ch}} \in \{50,100,200,400,800\}$), strict budget ($\alpha=0.01$, $D/\alpha=3800$), and score-definition ablations on all 28 SMD machines (\texttt{Chronos-Bolt-Small}, $N_{\mathrm{sys}}=200$).}" + "\n"
        r"\label{tab:sweeps}" + "\n"
        r"\begin{adjustbox}{max width=\textwidth}" + "\n"
        r"\begin{tabular}{@{}lcccccccc@{}}" + "\n"
        r"\toprule" + "\n"
        r"\textbf{Regime} & \textbf{$P_{\mathrm{sat}}$} & \textbf{Bonf-Det} & \textbf{HMP} & \textbf{MaxRank-S} & \textbf{MaxRank-NS} & \textbf{LREx-OC} & \textbf{LREx-OC} & \textbf{WREx-ACI} \\" + "\n"
        r" & & \textbf{Ev-Rec} & \textbf{Ev-Rec} & \textbf{Ev-Rec} & \textbf{FAR} & \textbf{FAR} & \textbf{Ev-Rec} & \textbf{FAR} \\" + "\n"
        r"\midrule" + "\n"
        + "\n".join(rows_t3) + "\n"
        r"\bottomrule" + "\n"
        r"\end{tabular}" + "\n"
        r"\end{adjustbox}" + "\n"
        r"\end{snwidetable}"
    )
    tex_blocks.append(tab3)

    # Table 4: Winsorisation-cap (tau) ablation on real SMD (only if the ablation has been run)
    tau_p = RES_ROOT / "tau_ablation_smd.json"
    if tau_p.exists():
        tau = json.loads(tau_p.read_text(encoding="utf-8"))
        rows_t4 = []
        for bb, entry in tau["backbones"].items():
            label = dict(bb_order).get(bb, bb)
            first = True
            for tkey in ("1", "3", "10", "inf"):
                s = entry["taus"][tkey]["summary"]["max_wrex_oc"]
                thr = entry["taus"][tkey]["diagnostics"]["median_max_wrex_thr"]
                tlbl = r"$\tau=\infty$ (no cap)" if tkey == "inf" else rf"$\tau={tkey}$"
                rows_t4.append(
                    rf"{label if first else ''} & {tlbl} & {s['far_mean']:.4f} & {s['point_f1_mean']:.4f} & "
                    rf"{s['event_recall_mean']:.4f} & {s['event_f1_mean']:.4f} & {thr:.2f} \\"
                )
                first = False
            for m, lbl in (("max_lrex_oc", r"\texttt{Max-LREx + OC} (unbounded)"), ("max_robustz_oc", r"\texttt{Max-RobustZ + OC} (unbounded)")):
                s = entry["taus"]["3"]["summary"][m]
                thr_m = float(np.median(entry["per_machine"]["3"][m]["med_threshold"]))
                rows_t4.append(
                    rf" & {lbl} & {s['far_mean']:.4f} & {s['point_f1_mean']:.4f} & "
                    rf"{s['event_recall_mean']:.4f} & {s['event_f1_mean']:.4f} & {thr_m:.2f} \\"
                )
            rows_t4.append(r"\midrule")
        if rows_t4 and rows_t4[-1] == r"\midrule":
            rows_t4.pop()
        tab4 = (
            r"\begin{snwidetable}[!htbp]" + "\n"
            r"\caption{Winsorisation-cap ablation for \texttt{Max-WREx + OC} on all 28 SMD machines ($N_{\mathrm{ch}}=N_{\mathrm{sys}}=200$, $\alpha=0.05$, native $[0,1]$ scale). The cap $\tau$ bounds the anomaly signal at $\log(N_{\mathrm{ch}}+1)+\tau$; the unbounded reference aggregators \texttt{Max-LREx + OC} and \texttt{Max-RobustZ + OC} are shown for comparison. Med.\ thr.\ is the median Stage-2 conformal threshold across machines.}" + "\n"
            r"\label{tab:tau}" + "\n"
            r"\begin{adjustbox}{max width=\textwidth}" + "\n"
            r"\begin{tabular}{@{}llccccc@{}}" + "\n"
            r"\toprule" + "\n"
            r"\textbf{Backbone} & \textbf{Aggregator} & \textbf{FAR} & \textbf{Pt-F1} & \textbf{Ev-Rec} & \textbf{Ev-F1} & \textbf{Med.\ thr.} \\" + "\n"
            r"\midrule" + "\n"
            + "\n".join(rows_t4) + "\n"
            r"\bottomrule" + "\n"
            r"\end{tabular}" + "\n"
            r"\end{adjustbox}" + "\n"
            r"\end{snwidetable}"
        )
        tex_blocks.append(tab4)

    main_blocks = [b for b in tex_blocks if "tab:tau" not in b]
    sup_blocks = [b for b in tex_blocks if "tab:tau" in b]
    (PAPER_ROOT / "tables_generated.tex").write_text("\n\n".join(main_blocks) + "\n", encoding="utf-8")
    if sup_blocks:
        (PAPER_ROOT / "tables_supplementary.tex").write_text("\n\n".join(sup_blocks) + "\n", encoding="utf-8")
    print(f"Wrote stats_summary.json and paper/tables_generated.tex ({len(primary_files)} backbones).")
    for k, v in paired_results.items():
        print(f"  {k:42s}: diff={v['mean_diff']:+.4f} [{v['ci95_lo']:+.4f}, {v['ci95_hi']:+.4f}] p_holm={v['p_holm']:.2e} (W/T/L={v['wins_a']}/{v['ties']}/{v['wins_b']})")


if __name__ == "__main__":
    main()
