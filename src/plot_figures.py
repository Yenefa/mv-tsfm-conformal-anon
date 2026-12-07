"""Generate publication-grade vector PDF + 300-DPI PNG figures for the manuscript."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.aggregators import (
    calibrate_system_aci,
    calibrate_system_oc,
    causal_channel_stats,
    compute_cqr_scores,
    compute_system_scores_and_analytic_alarms,
)

from src.paths import CACHE_ROOT, FIG_ROOT, RES_ROOT

FIG_ROOT.mkdir(parents=True, exist_ok=True)

# Publication typography & colorblind-safe Okabe-Ito palette
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9.5,
    "axes.titlesize": 10.0,
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.0,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.28,
    "grid.linestyle": "--",
})

C_BLUE = "#0072B2"
C_ORANGE = "#D55E00"
C_GREEN = "#009E73"
C_PURPLE = "#CC79A7"
C_YELLOW = "#E69F00"
C_SKY = "#56B4E9"
C_BLACK = "#222222"
C_GRAY = "#777777"


def save_fig(fig: plt.Figure, stem: str) -> None:
    fig.savefig(FIG_ROOT / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(FIG_ROOT / f"{stem}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {stem}.pdf / .png")


def fig1_theory_barriers() -> None:
    th = json.loads((RES_ROOT / "theory_verification.json").read_text(encoding="utf-8"))
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.55))

    # Panel (a): Prop 1a Bonferroni Step vs Ramp
    ax = axes[0]
    t1 = th["T1_bonferroni"]
    ns = [r["N"] for r in t1]
    ax.plot(ns, [r["det_pow_theory"] for r in t1], "-", color=C_ORANGE, lw=2.0, label="Bonf-Det (theory)")
    ax.scatter(ns, [r["det_pow_mc"] for r in t1], color=C_ORANGE, s=26, zorder=5, label="Bonf-Det (MC)")
    ax.plot(ns, [r["rand_pow_theory"] for r in t1], "--", color=C_BLUE, lw=2.0, label="Bonf-Rand (theory)")
    ax.scatter(ns, [r["rand_pow_mc"] for r in t1], color=C_BLUE, marker="s", s=24, zorder=5, label="Bonf-Rand (MC)")
    ax.axvline(759, color=C_BLACK, ls=":", lw=1.2)
    ax.annotate(r"$N=\lceil D/\alpha\rceil-1=759$", xy=(759, 0.52), xytext=(410, 0.42),
                arrowprops=dict(arrowstyle="->", color=C_BLACK, lw=0.9), fontsize=8)
    ax.set_xlabel(r"Channel window size $N$")
    ax.set_ylabel(r"Sparse ($k=1$) $\infty$-SNR power")
    ax.set_title("(a) Prop. 1: Bonferroni Granularity Barrier")
    ax.set_ylim(-0.04, 1.06)
    ax.legend(loc="upper left", frameon=True, framealpha=0.9, fontsize=7.5)

    # Panel (b): Prop 1b/1c Flat-channel CCT anti-cancellation & Fisher dependence FAR (N=200 & N=800)
    ax = axes[1]
    t2 = th["T2_combiners_flat"]
    # Compare N=800 (above D/alpha!) with m_flat=0 vs m_flat=10 at rho=0.5
    sub_m0 = [r for r in t2 if r["N"] == 800 and r["rho"] == 0.5 and r["m_flat"] == 0][0]
    sub_m10 = [r for r in t2 if r["N"] == 800 and r["rho"] == 0.5 and r["m_flat"] == 10][0]
    cats = ["CCT-Raw\n(Pwr)", "CCT-Clip\n(Pwr)", "CCT-Mid\n(Pwr)", "HMP\n(Pwr)", "Fisher\n(Null FAR)"]
    v0 = [sub_m0["cct_raw_pow"], sub_m0["cct_clip_pow"], sub_m0["cct_midflat_pow"], sub_m0["hmp_pow"], sub_m0["fisher_far"]]
    v10 = [sub_m10["cct_raw_pow"], sub_m10["cct_clip_pow"], sub_m10["cct_midflat_pow"], sub_m10["hmp_pow"], sub_m10["fisher_far"]]
    x = np.arange(len(cats))
    w = 0.36
    ax.bar(x - w / 2, v0, w, color=C_SKY, edgecolor=C_BLACK, lw=0.6, label=r"$m_{\mathrm{flat}}=0$")
    ax.bar(x + w / 2, v10, w, color=C_ORANGE, edgecolor=C_BLACK, lw=0.6, label=r"$m_{\mathrm{flat}}=10$ (SMD-like)")
    ax.axhline(0.05, color=C_BLACK, ls="--", lw=1.0, label=r"Nominal $\alpha=0.05$")
    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=7.8)
    ax.set_ylabel("Probability / Rate")
    ax.set_title(r"(b) Prop. 1: Flat-Channel Trap ($N=800, \rho=0.5$)")
    ax.set_ylim(0, 1.24)
    ax.legend(loc="upper left", ncol=2, frameon=True, framealpha=0.92, fontsize=7.0)

    # Panel (c): Prop 2 Discrete Max-Rank Ceiling Saturation (D_live=38, N_sys=200)
    ax = axes[2]
    t3 = [r for r in th["T3_maxrank_ceiling"] if r["d_live"] == 38]
    nch = [r["n_ch"] for r in t3]
    ax.plot(nch, [r["p_sat_exact"] for r in t3], "-", color=C_PURPLE, lw=2.0, label=r"$P_{\mathrm{sat}}$ (exact binom.)")
    ax.scatter(nch, [r["p_sat_mc"] for r in t3], color=C_PURPLE, s=24, zorder=5)
    ax.plot(nch, [r["strict_inf_pow"] for r in t3], "-o", color=C_GREEN, lw=1.8, ms=4, label="Max-Rank strict power")
    ax.plot(nch, [r["nonstr_far"] for r in t3], "--^", color=C_ORANGE, lw=1.8, ms=4, label="Max-Rank non-strict FAR")
    ax.axhline(0.05, color=C_BLACK, ls=":", lw=1.1, label=r"Target $\alpha=0.05$")
    ax.set_xlabel(r"Channel window $N_{\mathrm{ch}}$ ($N_{\mathrm{sys}}=200$)")
    ax.set_ylabel("Probability / Rate")
    ax.set_title(r"(c) Prop. 2: Discrete Max-Rank Dilemma")
    ax.set_ylim(-0.04, 1.12)
    ax.legend(loc="center left", bbox_to_anchor=(0.06, 0.48), frameon=True, framealpha=0.92, fontsize=7.0)

    fig.tight_layout()
    save_fig(fig, "fig1_theory_barriers")


def fig2_window_phase_transition() -> None:
    st = json.loads((RES_ROOT / "stats_summary.json").read_text(encoding="utf-8"))
    sw = st["window_sweep_summary"]
    dg = st["window_sweep_diag"]
    ns = [50, 100, 200, 400, 800]
    n_keys = [str(n) for n in ns if str(n) in sw]
    ns = [int(k) for k in n_keys]

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.7))

    # Panel (a): Real SMD False-Alarm Rate across N_ch
    ax = axes[0]
    series = [
        ("bonf_det", "Bonf-Det", C_GRAY, "v", ":"),
        ("fisher", "Fisher", C_YELLOW, "D", "-."),
        ("max_rank_strict_oc", "Max-Rank (strict)", C_PURPLE, "x", "--"),
        ("max_rank_nonstr_oc", "Max-Rank (non-str.)", C_ORANGE, "^", "--"),
        ("max_lrex_oc", "Max-LREx + OC", C_BLUE, "o", "-"),
        ("max_wrex_aci", "Max-WREx + ACI", C_GREEN, "s", "-"),
    ]
    for m, lbl, col, mk, ls in series:
        vals = [sw[str(n)][m]["far_mean"] for n in ns]
        ax.plot(ns, vals, linestyle=ls, marker=mk, color=col, lw=1.8, ms=5.5, label=lbl)
    ax.axhline(0.05, color=C_BLACK, ls="--", lw=1.2, label=r"Nominal $\alpha=0.05$")
    ax.axvline(759, color=C_BLACK, ls=":", lw=1.0)
    ax.set_xlabel(r"Channel calibration window $N_{\mathrm{ch}}$")
    ax.set_ylabel("Mean Normal-Step FAR (28 machines)")
    ax.set_title("(a) Real SMD False-Alarm Calibration vs. Window Size")
    ax.set_xticks(ns)
    ax.legend(loc="upper right", frameon=True, framealpha=0.9, fontsize=7.5, ncol=2)

    # Panel (b): Real SMD Event Recall across N_ch
    ax = axes[1]
    series_b = [
        ("bonf_det", "Bonf-Det", C_GRAY, "v", ":"),
        ("hmp", "HMP", C_SKY, "d", "-."),
        ("max_rank_strict_oc", "Max-Rank (strict)", C_PURPLE, "x", "--"),
        ("max_lrex_oc", "Max-LREx + OC", C_BLUE, "o", "-"),
        ("max_wrex_oc", "Max-WREx + OC", C_ORANGE, "^", "-"),
        ("max_wrex_aci", "Max-WREx + ACI", C_GREEN, "s", "-"),
    ]
    for m, lbl, col, mk, ls in series_b:
        vals = [sw[str(n)][m]["event_recall_mean"] for n in ns]
        ax.plot(ns, vals, linestyle=ls, marker=mk, color=col, lw=1.8, ms=5.5, label=lbl)
    ax.axvline(759, color=C_BLACK, ls=":", lw=1.0)
    ax.annotate(r"$D/\alpha=760$", xy=(759, 0.72), xytext=(480, 0.72),
                arrowprops=dict(arrowstyle="->", color=C_BLACK, lw=0.9), fontsize=8)
    ax.set_xlabel(r"Channel calibration window $N_{\mathrm{ch}}$")
    ax.set_ylabel("Mean Event Recall (322 events)")
    ax.set_title("(b) Real SMD Event-Detection Phase Transition")
    ax.set_xticks(ns)
    ax.set_ylim(-0.04, 1.08)
    ax.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=7.5)

    fig.tight_layout()
    save_fig(fig, "fig2_window_phase_transition")


def fig3_scale_invariance_stress() -> None:
    st = json.loads((RES_ROOT / "stats_summary.json").read_text(encoding="utf-8"))
    s_nat = st["primary_summaries"]["chronos_bolt_small"]
    s_het = st["hetero_summaries"]["chronos_bolt_small"]

    methods = [
        ("max_raw_oc", "Max-Raw"),
        ("l2_raw_oc", "L2-Raw"),
        ("mean_raw_oc", "Mean-Raw"),
        ("max_rex_eps_oc", "Max-REx (eps)"),
        ("max_rank_strict_oc", "Max-Rank (S)"),
        ("max_robustz_oc", "Max-RobZ"),
        ("max_wrex_oc", "Max-WREx"),
        ("max_lrex_oc", "Max-LREx"),
        ("max_wrex_aci", "WREx-ACI"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.0))
    x = np.arange(len(methods))
    w = 0.36

    for ax, metric, ylabel, title, ylim in [
        (axes[0], "event_recall_mean", "Mean Event Recall (28 machines)", "(a) Event Recall: Native [0,1] vs. Heterogeneous Units", (0, 1.18)),
        (axes[1], "point_f1_mean", "Mean Unadjusted Point-F1", "(b) Point-F1: Native [0,1] vs. Heterogeneous Units", (0, 0.112)),
    ]:
        v_nat = [s_nat[m][metric] for m, _ in methods]
        v_het = [s_het[m][metric] for m, _ in methods]
        ax.bar(x - w / 2, v_nat, w, color=C_SKY, edgecolor=C_BLACK, lw=0.6, label=r"Native $[0,1]$ SMD")
        ax.bar(x + w / 2, v_het, w, color=C_ORANGE, edgecolor=C_BLACK, lw=0.6, label=r"Heterogeneous Units ($10^{[-2,4]}$)")
        ax.set_xticks(x)
        ax.set_xticklabels([lbl for _, lbl in methods], rotation=28, ha="right", fontsize=8.0)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.set_ylim(*ylim)
        ax.legend(loc="upper right", ncol=2, frameon=True, framealpha=0.92, fontsize=7.5)

    fig.tight_layout()
    save_fig(fig, "fig3_scale_invariance_stress")


def fig4_cross_backbone_heatmap() -> None:
    st = json.loads((RES_ROOT / "stats_summary.json").read_text(encoding="utf-8"))
    bb_list = [
        ("chronos_bolt_tiny", "Chronos-Bolt-Tiny"),
        ("chronos_bolt_small", "Chronos-Bolt-Small"),
        ("chronos_2_uni", "Chronos-2 (Uni)"),
        ("chronos_2_mv", "Chronos-2 (MV)"),
        ("moirai_small", "Moirai-1.1-R-Small"),
        ("timesfm_25", "TimesFM-2.5-200M"),
        ("local_ar1", "Local AR(1)"),
        ("robust_z", "Robust Z/MAD"),
    ]
    bb_list = [(k, l) for k, l in bb_list if k in st["primary_summaries"]]

    methods = [
        ("bonf_det", "Bonf-Det"),
        ("fisher", "Fisher"),
        ("cct_clip", "CCT-Clip"),
        ("hmp", "HMP"),
        ("max_raw_oc", "Max-Raw"),
        ("max_rank_strict_oc", "MaxRank-S"),
        ("max_rank_nonstr_oc", "MaxRank-NS"),
        ("max_wrex_oc", "Max-WREx"),
        ("max_lrex_oc", "Max-LREx"),
        ("max_wrex_aci", "WREx-ACI"),
    ]

    far_mat = np.array([[st["primary_summaries"][bk][m]["far_mean"] for m, _ in methods] for bk, _ in bb_list])
    rec_mat = np.array([[st["primary_summaries"][bk][m]["event_recall_mean"] for m, _ in methods] for bk, _ in bb_list])

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.1))
    for ax, mat, title, cmap, vmin, vmax, is_far in [
        (axes[0], far_mat, r"(a) Mean Normal-Step FAR (Target $\alpha=0.05$)", "YlOrRd", 0.0, 0.25, True),
        (axes[1], rec_mat, "(b) Mean Event Recall Across All 28 Machines", "YlGnBu", 0.0, 1.0, False),
    ]:
        n_r, n_c = mat.shape
        # Vector heatmap (pcolormesh) instead of imshow so the PDF figure stays fully vector
        im = ax.pcolormesh(np.arange(n_c + 1), np.arange(n_r + 1), mat, cmap=cmap, vmin=vmin, vmax=vmax, shading="flat")
        ax.set_xlim(0, n_c)
        ax.set_ylim(n_r, 0)
        ax.set_xticks(np.arange(n_c) + 0.5)
        ax.set_xticklabels([lbl for _, lbl in methods], rotation=35, ha="right", fontsize=8)
        ax.set_yticks(np.arange(n_r) + 0.5)
        ax.set_yticklabels([lbl for _, lbl in bb_list], fontsize=8.5)
        ax.set_title(title)
        ax.grid(False)
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                val = mat[i, j]
                txt_col = "white" if ((not is_far and val > 0.62) or (is_far and val > 0.16)) else "black"
                ax.text(j + 0.5, i + 0.5, f"{val:.3f}", ha="center", va="center", color=txt_col, fontsize=7.0)
        # No colorbar: every cell is annotated with its value, and a colorbar would be the only raster object in the PDF.

    fig.tight_layout()
    save_fig(fig, "fig4_cross_backbone_heatmap")


def fig5_case_trace() -> None:
    """Pre-specified operational trace on machine-1-1 (Chronos-Bolt-Small, N=200, alpha=0.05)."""
    d = np.load(CACHE_ROOT / "chronos_bolt_small" / "machine-1-1.npz")
    y_true, y_label = d["y_true"].astype(np.float64), d["y_label"]
    q10, q50, q90 = d["q10"].astype(np.float64), d["q50"].astype(np.float64), d["q90"].astype(np.float64)
    scores = compute_cqr_scores(y_true, q10, q50, q90, mode="cqr_signed")
    pw = np.maximum(0.0, q90 - q10)
    stats = causal_channel_stats(scores, n_ch=200, beta=0.10, seed=20261207, pred_width=pw)
    an, sc = compute_system_scores_and_analytic_alarms(stats, n_ch=200, alpha=0.05)

    n_sys = 200
    y_ev = y_label[400:]
    # Pick first anomaly event after step 400 with clean surrounding context
    a_idx = np.where(y_ev > 0)[0]
    center = int(a_idx[0])
    lo = max(0, center - 180)
    hi = min(len(y_ev), center + 320)
    t_axis = np.arange(lo, hi)

    al_mr_s, thr_mr_s = calibrate_system_oc(sc["max_rank"], n_sys=n_sys, alpha=0.05, strict=True)
    al_lrex, thr_lrex = calibrate_system_oc(sc["max_lrex"], n_sys=n_sys, alpha=0.05, strict=True)
    al_aci, thr_aci = calibrate_system_aci(sc["max_wrex"], n_sys=n_sys, alpha=0.05, gamma=0.01, strict=True)
    al_fis = an["fisher"][n_sys:]

    fig, axes = plt.subplots(3, 1, figsize=(10.5, 5.8), sharex=True)

    # Panel 1: Discrete Max-Rank (saturated ceiling)
    ax = axes[0]
    ax.fill_between(t_axis, 0, 6.2, where=(y_ev[lo:hi] > 0), color="#FFCCCC", alpha=0.55, label="Ground-truth anomaly")
    ax.plot(t_axis, sc["max_rank"][n_sys + lo : n_sys + hi], color=C_PURPLE, lw=1.1, label="Max-Rank score")
    ax.plot(t_axis, thr_mr_s[lo:hi], "--", color=C_BLACK, lw=1.3, label=r"OC threshold ($\equiv\log 201$)")
    hits = t_axis[al_mr_s[lo:hi]]
    if len(hits):
        ax.scatter(hits, sc["max_rank"][n_sys + hits], color=C_ORANGE, s=20, zorder=5, label="Alarms")
    ax.set_ylabel("Max-Rank")
    ax.set_title(r"(a) Discrete Max-Rank (strict): Ceiling-Saturated Threshold ($\log 201 \approx 5.30$) Misses Real Anomaly")
    ax.set_ylim(2.5, 5.7)
    ax.legend(loc="lower right", frameon=True, framealpha=0.9, fontsize=7.5, ncol=3)

    # Panel 2: Fisher's method (false-alarm flood under cross-channel correlation)
    ax = axes[1]
    f_stat = sc["sys_fisher"][n_sys + lo : n_sys + hi]
    ax.fill_between(t_axis, 0, np.max(f_stat) * 1.15, where=(y_ev[lo:hi] > 0), color="#FFCCCC", alpha=0.55)
    ax.plot(t_axis, f_stat, color=C_YELLOW, lw=1.1, label=r"Fisher $-2\sum\log p_d$")
    from scipy.stats import chi2
    f_thr = float(chi2.ppf(0.95, df=76))
    ax.axhline(f_thr, ls="--", color=C_BLACK, lw=1.3, label=rf"$\chi^2_{{76,0.95}}={f_thr:.1f}$")
    fh = t_axis[al_fis[lo:hi]]
    ax.scatter(fh, sc["sys_fisher"][n_sys + fh], color=C_ORANGE, s=12, alpha=0.8, zorder=5, label=f"Alarms ({len(fh)} in span)")
    ax.set_ylabel("Fisher stat")
    ax.set_title("(b) Analytic Fisher: Positive Cross-Channel Correlation Triggers Persistent False-Alarm Flood")
    ax.legend(loc="upper right", frameon=True, framealpha=0.9, fontsize=7.5, ncol=3)

    # Panel 3: Proposed Max-LREx + OC (and Max-WREx + ACI markers)
    ax = axes[2]
    ls_stat = sc["max_lrex"][n_sys + lo : n_sys + hi]
    ax.fill_between(t_axis, 0, np.max(ls_stat) * 1.15, where=(y_ev[lo:hi] > 0), color="#FFCCCC", alpha=0.55)
    ax.plot(t_axis, ls_stat, color=C_BLUE, lw=1.1, label="Max-LREx score")
    ax.plot(t_axis, thr_lrex[lo:hi], "--", color=C_BLACK, lw=1.3, label="System OC threshold")
    lh = t_axis[al_lrex[lo:hi]]
    ax.scatter(lh, sc["max_lrex"][n_sys + lh], color=C_GREEN, s=18, zorder=5, label=f"LREx alarms ({len(lh)})")
    ax.set_ylabel("Max-LREx")
    ax.set_xlabel("Evaluated timestamp index (SMD machine-1-1, Chronos-Bolt-Small)")
    ax.set_title("(c) Proposed Max-LREx + OC: Continuous Tail Breaks Ceiling & Detects Event Cleanly at Nominal FAR")
    ax.legend(loc="upper right", frameon=True, framealpha=0.9, fontsize=7.5, ncol=3)

    fig.tight_layout()
    save_fig(fig, "fig5_case_trace")


def main() -> None:
    fig1_theory_barriers()
    fig2_window_phase_transition()
    fig3_scale_invariance_stress()
    fig4_cross_backbone_heatmap()
    fig5_case_trace()
    print("ALL 5 FIGURES GENERATED SUCCESSFULLY!")


if __name__ == "__main__":
    main()
