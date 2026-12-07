"""Sensitivity check: Exact 1-step-ahead (H=1) vs block-horizon (H=32) forecasting on all 28 SMD machines.

Evaluates Chronos-Bolt-Small on every SMD machine, selecting a contiguous 3,200-step segment
placed around real anomaly events on each machine, and tests whether the multi-channel aggregation
conclusions hold under exact 1-step forecasting. The aggregation protocol is identical to the primary
benchmark, including the predictive-interval-width term of the scale-invariant spread estimator.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Tuple
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.aggregators import (
    calibrate_system_aci,
    calibrate_system_oc,
    causal_channel_stats,
    compute_cqr_scores,
    compute_system_scores_and_analytic_alarms,
    evaluate_predictions,
)

from src.paths import MODEL_CACHE, RES_ROOT, SMD_ROOT

OUT_PATH = RES_ROOT / "h1_vs_h32_sensitivity.json"
MACHINES = (
    [f"machine-1-{i}" for i in range(1, 9)]
    + [f"machine-2-{i}" for i in range(1, 10)]
    + [f"machine-3-{i}" for i in range(1, 12)]
)


def pick_event_window(y: np.ndarray, ctx_len: int = 256, span: int = 3200) -> Tuple[int, int]:
    """Pick a deterministic contiguous span starting at a multiple of 32 that covers anomaly events."""
    anom_idx = np.where(y[ctx_len:] > 0)[0] + ctx_len
    if len(anom_idx) == 0:
        return ctx_len, min(len(y), ctx_len + span)
    first_a = int(anom_idx[0])
    # Place at least 600 nominal warmup steps before first anomaly when possible
    start = max(ctx_len, first_a - 640)
    # Align start to ctx_len + 32*k so H=32 blocks align cleanly
    start = ctx_len + ((start - ctx_len) // 32) * 32
    end = min(len(y), start + span)
    end = start + ((end - start) // 32) * 32
    return start, end


def eval_slice(y_true, y_label, q10, q50, q90, n_ch=200, n_sys=200, alpha=0.05):
    scores = compute_cqr_scores(y_true, q10, q50, q90, mode="cqr_signed")
    pred_width = np.maximum(0.0, q90 - q10)
    stats = causal_channel_stats(scores, n_ch=n_ch, beta=0.10, seed=20261207, pred_width=pred_width)
    an, sc = compute_system_scores_and_analytic_alarms(stats, n_ch=n_ch, alpha=alpha)
    y_eval = y_label[n_ch + n_sys :]
    out = {}
    for m in ("bonf_det", "bonf_rand", "fisher", "cct_raw", "cct_clip", "cct_midflat", "hmp"):
        out[m] = evaluate_predictions(y_eval, an[m][n_sys:])
    for out_n, k, strict in [
        ("max_raw_oc", "max_raw", True),
        ("l2_raw_oc", "l2_raw", True),
        ("mean_raw_oc", "mean_raw", True),
        ("max_rank_strict_oc", "max_rank", True),
        ("max_rank_nonstr_oc", "max_rank", False),
        ("topk_rank_oc", "topk_rank", True),
        ("max_rex_eps_oc", "max_rex_eps", True),
        ("max_wrex_oc", "max_wrex", True),
        ("topk_wrex_oc", "topk_wrex", True),
        ("max_lrex_oc", "max_lrex", True),
        ("topk_lrex_oc", "topk_lrex", True),
        ("lse_wrex_oc", "lse_wrex", True),
    ]:
        al, _ = calibrate_system_oc(sc[k], n_sys=n_sys, alpha=alpha, strict=strict)
        out[out_n] = evaluate_predictions(y_eval, al)
    al_a, _ = calibrate_system_aci(sc["max_wrex"], n_sys=n_sys, alpha=alpha, gamma=0.01, strict=True)
    out["max_wrex_aci"] = evaluate_predictions(y_eval, al_a)
    return out


def main() -> None:
    from chronos import BaseChronosPipeline
    from numpy.lib.stride_tricks import sliding_window_view

    t0 = time.perf_counter()
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    pipe = BaseChronosPipeline.from_pretrained(str(MODEL_CACHE / "amazon__chronos-bolt-small"), device_map="cuda", torch_dtype=dtype)

    ctx_len = 256
    per_machine = []
    for mname in MACHINES:
        x = np.loadtxt(SMD_ROOT / "test" / f"{mname}.txt", delimiter=",", dtype=np.float32)
        y = np.loadtxt(SMD_ROOT / "test_label" / f"{mname}.txt", dtype=np.int8)
        s0, s1 = pick_event_window(y, ctx_len=ctx_len, span=3200)
        n_steps = s1 - s0
        D = x.shape[1]

        # 1) Exact H=1 one-step-ahead contexts for every step t in [s0, s1)
        src = x[s0 - ctx_len : s1 - 1]  # length n_steps + ctx_len - 1
        win = sliding_window_view(src, window_shape=ctx_len, axis=0)  # (n_steps, D, ctx_len)
        ctxs_h1 = np.ascontiguousarray(win.reshape(n_steps * D, ctx_len))
        outs_h1 = []
        with torch.inference_mode():
            for i in range(0, len(ctxs_h1), 1024):
                q, _ = pipe.predict_quantiles(torch.from_numpy(ctxs_h1[i:i+1024]), prediction_length=1, quantile_levels=[0.1, 0.5, 0.9])
                outs_h1.append(q[:, 0, :].cpu().float().numpy())
        p1 = np.concatenate(outs_h1, axis=0).reshape(n_steps, D, 3)
        q10_1, q50_1, q90_1 = np.minimum(p1[:, :, 0], p1[:, :, 1]), p1[:, :, 1], np.maximum(p1[:, :, 2], p1[:, :, 1])

        # 2) H=32 block-horizon on the exact same slice
        starts = list(range(s0, s1, 32))
        ctxs_32 = np.stack([x[st - ctx_len : st].T for st in starts], axis=0).reshape(len(starts) * D, ctx_len)
        outs_32 = []
        with torch.inference_mode():
            for i in range(0, len(ctxs_32), 1024):
                q, _ = pipe.predict_quantiles(torch.from_numpy(ctxs_32[i:i+1024]), prediction_length=32, quantile_levels=[0.1, 0.5, 0.9])
                outs_32.append(q.cpu().float().numpy())
        p32 = np.concatenate(outs_32, axis=0).reshape(len(starts), D, 32, 3).transpose(0, 2, 1, 3).reshape(n_steps, D, 3)
        q10_32, q50_32, q90_32 = np.minimum(p32[:, :, 0], p32[:, :, 1]), p32[:, :, 1], np.maximum(p32[:, :, 2], p32[:, :, 1])

        res_h1 = eval_slice(x[s0:s1], y[s0:s1], q10_1, q50_1, q90_1)
        res_h32 = eval_slice(x[s0:s1], y[s0:s1], q10_32, q50_32, q90_32)
        per_machine.append({"machine": mname, "start": s0, "end": s1, "h1": res_h1, "h32": res_h32})
        print(f"[H1 vs H32] {mname} [{s0}:{s1}] done", flush=True)

    methods = list(per_machine[0]["h1"].keys())
    summary = {}
    for mode in ("h1", "h32"):
        summary[mode] = {}
        for m in methods:
            summary[mode][m] = {
                "far_mean": round(float(np.mean([r[mode][m]["far"] for r in per_machine])), 4),
                "point_f1_mean": round(float(np.mean([r[mode][m]["point_f1"] for r in per_machine])), 4),
                "event_recall_mean": round(float(np.mean([r[mode][m]["event_recall"] for r in per_machine])), 4),
                "event_f1_mean": round(float(np.mean([r[mode][m]["event_f1"] for r in per_machine])), 4),
            }

    payload = {
        "backbone": "chronos_bolt_small",
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "machines": MACHINES,
        "summary": summary,
        "per_machine": per_machine,
    }
    OUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"H1 vs H32 sensitivity DONE in {payload['elapsed_seconds']}s -> {OUT_PATH}")
    for m in ("bonf_det", "bonf_rand", "fisher", "cct_clip", "hmp", "max_raw_oc", "max_rank_strict_oc", "max_rank_nonstr_oc", "max_wrex_oc", "max_lrex_oc", "topk_wrex_oc", "max_wrex_aci"):
        a = summary["h1"][m]; b = summary["h32"][m]
        print(f"  {m:19s} | H1: FAR={a['far_mean']:.4f} EvRec={a['event_recall_mean']:.4f} EvF1={a['event_f1_mean']:.4f} || H32: FAR={b['far_mean']:.4f} EvRec={b['event_recall_mean']:.4f} EvF1={b['event_f1_mean']:.4f}")


if __name__ == "__main__":
    main()
