"""Core multivariate online conformal aggregation methods and evaluation metrics.

All scoring and calibration operations are strictly causal: decisions at step t depend only
on observations/scores from strictly prior steps (< t) and the current score vector s_t.

Scale-Invariance Design (v3, constructively exact degree-0 homogeneous):
  To guarantee BOTH (a) exact zero-IQR glitch boundedness AND (b) bit-for-bit exact invariance
  to arbitrary positive per-channel unit rescaling (y_d -> c_d * y_d for any c_d > 0) across
  ALL channels including strictly constant/degenerate ones, the per-channel tail normalization
  uses strictly per-channel causal spread estimators with ZERO cross-channel pooling:
    delta_{t,d} = max(IQR_{t,d}, Q95_{t,d} - Q50_{t,d}, 0.25 * (max_W - min_W), w_pred_{t,d})
  A channel's continuous excess term is active iff delta_{t,d} > 1e-12 * (|Q50| + |Q_hi| + |s_{t,d}|),
  which is strictly homogeneous of degree 0 under (y_d, q_d) -> (c_d y_d, c_d q_d).
  Strictly degenerate zero-spread channels receive excess 0 (pure scale-invariant discrete rank),
  eliminating cross-channel unit leakage, zero-IQR /eps explosion, and the pooled-floor hyperparameter.
"""
from __future__ import annotations

import bisect
import math
from collections import deque
from typing import Dict, List, Optional, Tuple
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.stats import chi2


def compute_cqr_scores(
    y_true: np.ndarray,
    q10: np.ndarray,
    q50: np.ndarray,
    q90: np.ndarray,
    mode: str = "cqr_signed",
) -> np.ndarray:
    """Compute per-channel nonconformity scores s_{t,d}."""
    if mode == "cqr_signed":
        return np.maximum(q10 - y_true, y_true - q90).astype(np.float64)
    if mode == "cqr_hinge":
        return np.maximum(0.0, np.maximum(q10 - y_true, y_true - q90)).astype(np.float64)
    if mode == "abs_err":
        return np.abs(y_true - q50).astype(np.float64)
    raise ValueError(f"Unknown score mode: {mode}")


def causal_channel_stats(
    scores: np.ndarray,
    n_ch: int = 200,
    beta: float = 0.10,
    seed: int = 20261207,
    pred_width: Optional[np.ndarray] = None,
) -> Dict[str, np.ndarray]:
    """Compute strictly causal per-channel empirical conformal p-values and rolling quantiles.

    Uses exact float64 CUDA unfold+sort when available for large arrays (> 5000 steps)
    and falls back transparently to NumPy CPU partition for small arrays or CPU-only hosts.
    """
    T, D = scores.shape
    if T <= n_ch:
        raise ValueError(f"Series length {T} must exceed n_ch={n_ch}")
    n_out = T - n_ch
    rng = np.random.default_rng(seed)

    i25 = int(0.25 * (n_ch - 1))
    i50 = int(0.50 * (n_ch - 1))
    i75 = int(0.75 * (n_ch - 1))
    ihi = int((1.0 - beta) * (n_ch - 1))
    i95 = int(0.95 * (n_ch - 1))
    inv_n1 = 1.0 / (n_ch + 1.0)

    use_cuda = False
    if n_out >= 4000:
        try:
            import torch
            use_cuda = torch.cuda.is_available()
        except Exception:
            use_cuda = False

    if use_cuda:
        import torch
        s_t = torch.from_numpy(np.ascontiguousarray(scores.astype(np.float64).T)).to("cuda")
        out_gt = torch.empty((D, n_out), dtype=torch.int32, device="cuda")
        out_eq = torch.empty((D, n_out), dtype=torch.int32, device="cuda")
        out_q = torch.empty((D, n_out, 7), dtype=torch.float64, device="cuda")
        idx = torch.tensor([0, i25, i50, i75, ihi, i95, n_ch - 1], dtype=torch.long, device="cuda")
        # Chunk along time when n_ch is large (e.g. N=800 -> 28k*800*8B = 180MB per ch, safe in 8GB VRAM)
        t_chunk = 8192 if n_ch >= 400 else n_out
        with torch.no_grad():
            for ch in range(D):
                row = s_t[ch]
                for st in range(0, n_out, t_chunk):
                    ed = min(st + t_chunk, n_out)
                    w = row[st : ed + n_ch - 1].unfold(0, n_ch, 1)  # (m, n_ch)
                    c = row[st + n_ch : ed + n_ch].unsqueeze(1)
                    out_gt[ch, st:ed] = (w > c).sum(dim=1)
                    out_eq[ch, st:ed] = (w == c).sum(dim=1)
                    ws, _ = torch.sort(w, dim=1)
                    out_q[ch, st:ed] = ws.index_select(1, idx)
        n_gt = out_gt.cpu().numpy().T.astype(np.float64)
        n_eq = out_eq.cpu().numpy().T.astype(np.float64)
        q_all = out_q.cpu().numpy().transpose(1, 0, 2)  # (n_out, D, 7)
        del s_t, out_gt, out_eq, out_q, idx

        n_ge = n_gt + n_eq
        p_det = (1.0 + n_ge) * inv_n1
        u = rng.random((n_out, D))
        p_rand = (n_gt + u * (1.0 + n_eq)) * inv_n1
        p_midflat = (0.5 + n_gt + 0.5 * n_eq) * inv_n1

        wmin = q_all[:, :, 0]
        q25 = q_all[:, :, 1]
        q50 = q_all[:, :, 2]
        q75 = q_all[:, :, 3]
        q_hi = q_all[:, :, 4]
        q95 = q_all[:, :, 5]
        wmax = q_all[:, :, 6]
        iqr = q75 - q25
        rng_span = wmax - wmin
        is_flat = rng_span <= 1e-12
    else:
        p_det = np.empty((n_out, D), dtype=np.float64)
        p_rand = np.empty((n_out, D), dtype=np.float64)
        p_midflat = np.empty((n_out, D), dtype=np.float64)
        q50 = np.empty((n_out, D), dtype=np.float64)
        q_hi = np.empty((n_out, D), dtype=np.float64)
        q95 = np.empty((n_out, D), dtype=np.float64)
        iqr = np.empty((n_out, D), dtype=np.float64)
        rng_span = np.empty((n_out, D), dtype=np.float64)
        is_flat = np.empty((n_out, D), dtype=bool)
        kth = sorted(set([0, i25, i50, i75, ihi, i95, n_ch - 1]))
        chunk = 2048
        for start in range(0, n_out, chunk):
            end = min(start + chunk, n_out)
            block = scores[start : end + n_ch]
            win = sliding_window_view(block[:-1], window_shape=n_ch, axis=0)
            cur = scores[start + n_ch : end + n_ch]
            m = end - start
            cur3 = cur[:, :, None]
            n_gt_c = np.sum(win > cur3, axis=2)
            n_eq_c = np.sum(win == cur3, axis=2)
            n_ge_c = n_gt_c + n_eq_c
            p_det[start:end] = (1.0 + n_ge_c) * inv_n1
            u = rng.random((m, D))
            p_rand[start:end] = (n_gt_c + u * (1.0 + n_eq_c)) * inv_n1
            p_midflat[start:end] = (0.5 + n_gt_c + 0.5 * n_eq_c) * inv_n1
            wp = np.partition(win, kth, axis=2)
            q50[start:end] = wp[:, :, i50]
            q_hi[start:end] = wp[:, :, ihi]
            q95[start:end] = wp[:, :, i95]
            iqr[start:end] = wp[:, :, i75] - wp[:, :, i25]
            span_c = wp[:, :, n_ch - 1] - wp[:, :, 0]
            rng_span[start:end] = span_c
            is_flat[start:end] = span_c <= 1e-12

    res = {
        "cur": scores[n_ch:].astype(np.float64),
        "p_det": p_det,
        "p_rand": p_rand,
        "p_midflat": p_midflat,
        "q50": q50,
        "q_hi": q_hi,
        "q95": q95,
        "iqr": iqr,
        "rng_span": rng_span,
        "is_flat": is_flat,
    }
    if pred_width is not None:
        res["pred_width"] = np.maximum(0.0, pred_width[n_ch:].astype(np.float64))
    return res


def compute_system_scores_and_analytic_alarms(
    stats: Dict[str, np.ndarray],
    n_ch: int,
    alpha: float,
    kappa: float = 0.10,
    tau: float = 3.0,
    top_k: int = 3,
    lse_beta: float = 2.0,
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    """Compute Group A analytic alarms and Group B/C scalar system statistics A_t."""
    cur = stats["cur"]
    p_det = stats["p_det"]
    p_rand = stats["p_rand"]
    p_mid = stats["p_midflat"]
    q50 = stats["q50"]
    q_hi = stats["q_hi"]
    q95 = stats["q95"]
    iqr = stats["iqr"]
    rng_span = stats["rng_span"]
    pred_w = stats.get("pred_width")
    T_out, D = cur.shape
    k_eff = min(top_k, D)

    analytic_alarms: Dict[str, np.ndarray] = {}

    # 1. Deterministic Bonferroni
    analytic_alarms["bonf_det"] = np.min(p_det, axis=1) <= (alpha / D)

    # 2. Randomized Bonferroni
    analytic_alarms["bonf_rand"] = np.min(p_rand, axis=1) <= (alpha / D)

    # 3. Fisher's method
    fisher_stat = -2.0 * np.sum(np.log(np.clip(p_det, 1e-15, 1.0)), axis=1)
    fisher_thr = float(chi2.ppf(1.0 - alpha, df=2 * D))
    analytic_alarms["fisher"] = fisher_stat > fisher_thr

    # 4. Raw CCT
    cct_thr = math.tan(math.pi * (0.5 - alpha))
    with np.errstate(over="ignore", invalid="ignore"):
        raw_terms = np.where(p_det >= 1.0 - 1e-15, -1e16, np.tan(math.pi * (0.5 - p_det)))
    cct_raw_stat = np.mean(raw_terms, axis=1)
    analytic_alarms["cct_raw"] = cct_raw_stat > cct_thr

    # 5. Symmetrically Clipped CCT
    p_hi_clip = n_ch / (n_ch + 1.0)
    p_clip = np.clip(p_det, 1.0 / (n_ch + 1.0), p_hi_clip)
    cct_clip_stat = np.mean(np.tan(math.pi * (0.5 - p_clip)), axis=1)
    analytic_alarms["cct_clip"] = cct_clip_stat > cct_thr

    # 6. Flat-Safe Mid-Rank CCT
    cct_mid_stat = np.mean(np.tan(math.pi * (0.5 - np.clip(p_mid, 1e-12, 1.0 - 1e-12))), axis=1)
    analytic_alarms["cct_midflat"] = cct_mid_stat > cct_thr

    # 7. Harmonic Mean p-value (Wilson 2019)
    hmp_val = D / np.sum(1.0 / np.clip(p_det, 1e-15, 1.0), axis=1)
    analytic_alarms["hmp"] = hmp_val <= alpha

    # --- Group B & C Scalar System Statistics A_t ---
    scalar_scores: Dict[str, np.ndarray] = {}

    scalar_scores["max_raw"] = np.max(cur, axis=1)
    scalar_scores["l2_raw"] = np.sqrt(np.mean(np.maximum(cur, 0.0) ** 2, axis=1))
    scalar_scores["mean_raw"] = np.mean(cur, axis=1)

    # Strictly per-channel degree-0 homogeneous causal spread estimator (ZERO cross-channel unit leakage!):
    # Uses max(IQR, Q95-Q50, 0.25*range, pred_width). A channel is active for continuous excess iff
    # ch_spread > 1e-12 * (|q50| + |q_hi| + |cur|), which is invariant to ANY positive c_d > 0.
    # Strictly degenerate zero-spread channels receive continuous excess 0 (pure discrete rank r_{t,d}).
    ch_spread = np.maximum(iqr, np.maximum(q95 - q50, 0.25 * rng_span))
    if pred_w is not None:
        ch_spread = np.maximum(ch_spread, pred_w)

    ref_mag = np.abs(q50) + np.abs(q_hi) + np.abs(cur)
    active_spread = (ch_spread > 0.0) & (ch_spread > 1e-12 * ref_mag)
    denom = np.where(active_spread, ch_spread, 1.0)

    # Max Robust Z (constructively exact per-channel scale-invariant!)
    rob_z = np.where(active_spread, np.maximum(0.0, cur - q50) / denom, 0.0)
    scalar_scores["max_robustz"] = np.max(rob_z, axis=1)
    rob_part = np.partition(rob_z, D - k_eff, axis=1)[:, D - k_eff :]
    scalar_scores["topk_robustz"] = np.mean(rob_part, axis=1)

    # Pure Discrete Log-Rank scores r_{t,d} = -log(p_det)
    r_mat = -np.log(p_det)
    scalar_scores["max_rank"] = np.max(r_mat, axis=1)
    r_part = np.partition(r_mat, D - k_eff, axis=1)[:, D - k_eff :]
    scalar_scores["topk_rank"] = np.mean(r_part, axis=1)

    # Ablation: Naive eps-scaled Rank-Excess (MiniMax Adversarial Finding A1!)
    excess_num = np.maximum(0.0, cur - q_hi)
    rex_eps_mat = r_mat + excess_num / (iqr + 1e-8)
    scalar_scores["max_rex_eps"] = np.max(rex_eps_mat, axis=1)

    # Proposed 1: Winsorized Scale-Safe Rank-Excess (W-REx); tau=math.inf gives un-winsorized linear excess
    e_tilde = np.where(active_spread, excess_num / denom, 0.0)
    if math.isinf(tau):
        w_excess = e_tilde
    else:
        w_excess = tau * (e_tilde / (1.0 + e_tilde))
    wrex_mat = r_mat + w_excess
    scalar_scores["max_wrex"] = np.max(wrex_mat, axis=1)
    wrex_part = np.partition(wrex_mat, D - k_eff, axis=1)[:, D - k_eff :]
    scalar_scores["topk_wrex"] = np.mean(wrex_part, axis=1)

    # Proposed 2: Log-Damped Unbounded Scale-Safe Rank-Excess (L-REx)
    lrex_mat = r_mat + np.log1p(e_tilde)
    scalar_scores["max_lrex"] = np.max(lrex_mat, axis=1)
    lrex_part = np.partition(lrex_mat, D - k_eff, axis=1)[:, D - k_eff :]
    scalar_scores["topk_lrex"] = np.mean(lrex_part, axis=1)

    # SoftMax / LogSumExp W-REx
    m_max = np.max(wrex_mat, axis=1, keepdims=True)
    lse_wrex = m_max[:, 0] + (1.0 / lse_beta) * np.log(np.mean(np.exp(lse_beta * (wrex_mat - m_max)), axis=1))
    scalar_scores["lse_wrex"] = lse_wrex

    # System-Calibrated Fisher & Flat-Safe CCT
    scalar_scores["sys_fisher"] = fisher_stat
    scalar_scores["sys_cct_mid"] = cct_mid_stat

    return analytic_alarms, scalar_scores


def calibrate_system_oc(
    scores_1d: np.ndarray,
    n_sys: int = 200,
    alpha: float = 0.05,
    strict: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """Fixed-window rolling Online Conformal (OC) calibration on a 1D system statistic A_t."""
    T = len(scores_1d)
    if T <= n_sys:
        raise ValueError(f"Length {T} must exceed n_sys={n_sys}")
    win = sliding_window_view(scores_1d[:-1], window_shape=n_sys)
    cur = scores_1d[n_sys:]
    rank_1idx = math.ceil((1.0 - alpha) * (n_sys + 1))
    if rank_1idx > n_sys:
        thr = np.full_like(cur, np.inf)
    else:
        idx = max(0, rank_1idx - 1)
        thr = np.partition(win, idx, axis=1)[:, idx]
    alarms = (cur > thr) if strict else (cur >= thr)
    return alarms, thr


def calibrate_system_aci(
    scores_1d: np.ndarray,
    n_sys: int = 200,
    alpha: float = 0.05,
    gamma: float = 0.01,
    strict: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """Gibbs & Candes (2021) Adaptive Conformal Inference (ACI) over rolling buffer n_sys."""
    T = len(scores_1d)
    n_out = T - n_sys
    cur = scores_1d[n_sys:]
    alarms = np.zeros(n_out, dtype=bool)
    thrs = np.empty(n_out, dtype=np.float64)
    alpha_t = float(alpha)

    buf = sorted(scores_1d[:n_sys].tolist())
    for i in range(n_out):
        val = float(cur[i])
        if alpha_t <= 0.0:
            thr = math.inf
        elif alpha_t >= 1.0:
            thr = -math.inf
        else:
            rank_1idx = math.ceil((1.0 - alpha_t) * (n_sys + 1))
            if rank_1idx > n_sys:
                thr = math.inf
            elif rank_1idx <= 1:
                thr = buf[0]
            else:
                thr = buf[rank_1idx - 1]
        err = (val > thr) if strict else (val >= thr)
        alarms[i] = err
        thrs[i] = thr
        # Exact Gibbs & Candes (2021) unclipped recursion (Eq. 2 / Prop. 4.1):
        # alpha_t remains naturally in [-gamma, 1 + gamma] via thr=inf (alpha_t<=0) and thr=-inf (alpha_t>=1).
        alpha_t = alpha_t + gamma * (alpha - (1.0 if err else 0.0))

        old = float(scores_1d[i])
        pos = bisect.bisect_left(buf, old)
        del buf[pos]
        bisect.insort(buf, val)

    return alarms, thrs


def calibrate_system_gated_oc(
    scores_1d: np.ndarray,
    n_sys: int = 200,
    alpha: float = 0.05,
    strict: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """Alarm-Gated System OC (ablation): skips admitting confirmed alarm scores to the system buffer."""
    T = len(scores_1d)
    n_out = T - n_sys
    init = scores_1d[:n_sys].tolist()
    q_fifo = deque(init)
    buf = sorted(init)
    rank_1idx = math.ceil((1.0 - alpha) * (n_sys + 1))

    alarms = np.zeros(n_out, dtype=bool)
    thrs = np.empty(n_out, dtype=np.float64)
    for i in range(n_out):
        val = float(scores_1d[n_sys + i])
        if rank_1idx > n_sys:
            thr = math.inf
        else:
            thr = buf[max(0, rank_1idx - 1)]
        err = (val > thr) if strict else (val >= thr)
        alarms[i] = err
        thrs[i] = thr
        if not err:
            old = q_fifo.popleft()
            pos = bisect.bisect_left(buf, old)
            del buf[pos]
            q_fifo.append(val)
            bisect.insort(buf, val)
    return alarms, thrs


def evaluate_predictions(y_true: np.ndarray, alarms: np.ndarray) -> Dict[str, float]:
    """Rigorous TSAD evaluation metrics WITHOUT point-adjusted (PA) recall inflation."""
    y = (y_true > 0).astype(np.int8)
    a = alarms.astype(bool)

    normal = y == 0
    anom = y == 1
    n_norm = int(np.sum(normal))
    n_anom = int(np.sum(anom))

    fp = int(np.sum(a & normal))
    tp = int(np.sum(a & anom))

    far = fp / n_norm if n_norm > 0 else 0.0
    p_rec = tp / n_anom if n_anom > 0 else 0.0
    p_prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    p_f1 = (2.0 * p_prec * p_rec / (p_prec + p_rec)) if (p_prec + p_rec) > 0 else 0.0

    def get_segments(arr: np.ndarray) -> List[Tuple[int, int]]:
        b = arr.astype(np.int8)
        if not np.any(b):
            return []
        padded = np.empty(len(b) + 2, dtype=np.int8)
        padded[0] = 0
        padded[1:-1] = b
        padded[-1] = 0
        diff = np.diff(padded)
        starts = np.flatnonzero(diff == 1)
        ends = np.flatnonzero(diff == -1)
        return list(zip(starts.tolist(), ends.tolist()))

    gt_events = get_segments(anom)
    al_events = get_segments(a)

    if gt_events:
        ev_hits = sum(1 for s, e in gt_events if np.any(a[s:e]))
        ev_rec = ev_hits / len(gt_events)
    else:
        ev_rec = float("nan")

    if al_events:
        al_hits = sum(1 for s, e in al_events if np.any(anom[s:e]))
        ev_prec = al_hits / len(al_events)
    else:
        ev_prec = 0.0

    if not math.isnan(ev_rec) and (ev_prec + ev_rec) > 0:
        ev_f1 = 2.0 * ev_prec * ev_rec / (ev_prec + ev_rec)
    else:
        ev_f1 = 0.0

    return {
        "far": float(far),
        "point_recall": float(p_rec),
        "point_precision": float(p_prec),
        "point_f1": float(p_f1),
        "event_recall": float(ev_rec) if not math.isnan(ev_rec) else 0.0,
        "event_precision": float(ev_prec),
        "event_f1": float(ev_f1),
        "n_events": int(len(gt_events)),
        "n_alarm_episodes": int(len(al_events)),
        "n_alarms": int(tp + fp),
        "n_normal": n_norm,
        "n_anom": n_anom,
    }
