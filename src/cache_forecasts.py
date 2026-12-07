"""Cache strictly causal multi-step quantile forecasts (q10, q50, q90) on all 28 SMD machines (38 channels).

Backbones supported:
  - chronos_bolt_tiny   (Amazon Chronos-Bolt-Tiny, 9M, channel-independent)
  - chronos_bolt_small  (Amazon Chronos-Bolt-Small, 48M, channel-independent)
  - chronos_2_uni       (Amazon Chronos-2, 120M, channel-independent)
  - chronos_2_mv        (Amazon Chronos-2, 120M, native 38-channel group-attention)
  - moirai_small        (Salesforce Moirai-1.1-R-Small, 14M, masked-encoder mixture)
  - timesfm_25          (Google TimesFM-2.5-200M, 200M, decoder-only causal patch)
  - local_ar1           (Causal rolling OLS AR(1) 1-step Gaussian quantile baseline)
  - robust_z            (Causal rolling median/MAD quantile baseline)
"""
from __future__ import annotations

import argparse
import inspect
import json
import sys
import time
import types
from pathlib import Path
from typing import List, Tuple
import numpy as np
import torch

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.paths import CACHE_ROOT, MODEL_CACHE, SMD_ROOT

OUT_ROOT = CACHE_ROOT


def load_machine(path: Path) -> Tuple[np.ndarray, np.ndarray]:
    x = np.loadtxt(path, delimiter=",", dtype=np.float32)
    y = np.loadtxt(SMD_ROOT / "test_label" / path.name, dtype=np.int8)
    return x, y


def build_block_windows(x: np.ndarray, y: np.ndarray, ctx_len: int = 256, horizon: int = 32):
    T, D = x.shape
    starts = list(range(ctx_len, T - horizon + 1, horizon))
    n_win = len(starts)
    ctxs_3d = np.stack([x[s - ctx_len : s].T for s in starts], axis=0).astype(np.float32)  # (n_win, D, L)
    end_t = starts[-1] + horizon
    y_true = x[ctx_len:end_t].astype(np.float32)
    y_label = y[ctx_len:end_t].astype(np.int8)
    return starts, ctxs_3d, y_true, y_label


def reshape_uni_to_series(preds_uni: np.ndarray, n_win: int, D: int, horizon: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    # preds_uni: (n_win * D, horizon, 3) -> (n_win * horizon, D) per quantile
    p = preds_uni.reshape(n_win, D, horizon, 3).transpose(0, 2, 1, 3).reshape(n_win * horizon, D, 3)
    return p[:, :, 0].astype(np.float32), p[:, :, 1].astype(np.float32), p[:, :, 2].astype(np.float32)


def reshape_mv_to_series(preds_mv: np.ndarray, n_win: int, D: int, horizon: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    # preds_mv: (n_win, D, horizon, 3) -> (n_win * horizon, D)
    p = preds_mv.transpose(0, 2, 1, 3).reshape(n_win * horizon, D, 3)
    return p[:, :, 0].astype(np.float32), p[:, :, 1].astype(np.float32), p[:, :, 2].astype(np.float32)


def run_local_ar1(x: np.ndarray, y: np.ndarray, ctx_len: int = 256, horizon: int = 32):
    """Exact 1-step-ahead causal rolling OLS AR(1) over the same evaluated span [ctx_len : end_t)."""
    T, D = x.shape
    end_t = ctx_len + ((T - ctx_len) // horizon) * horizon
    n_eval = end_t - ctx_len
    q10 = np.empty((n_eval, D), dtype=np.float32)
    q50 = np.empty((n_eval, D), dtype=np.float32)
    q90 = np.empty((n_eval, D), dtype=np.float32)
    z90 = 1.2815515655446004  # Phi^{-1}(0.90)

    # Vectorized sliding window AR(1) via cumulative sums for O(T*D) speed
    w = 64  # local causal lookback for AR(1) fit
    x64 = x.astype(np.float64)
    # Precompute pairwise sums over lag-1 pairs (x[t-1], x[t])
    x_prev = x64[:-1]  # index i corresponds to pair (x[i], x[i+1])
    x_curr = x64[1:]
    cs_x = np.vstack([np.zeros((1, D)), np.cumsum(x_prev, axis=0)])
    cs_y = np.vstack([np.zeros((1, D)), np.cumsum(x_curr, axis=0)])
    cs_xx = np.vstack([np.zeros((1, D)), np.cumsum(x_prev * x_prev, axis=0)])
    cs_yy = np.vstack([np.zeros((1, D)), np.cumsum(x_curr * x_curr, axis=0)])
    cs_xy = np.vstack([np.zeros((1, D)), np.cumsum(x_prev * x_curr, axis=0)])

    # For predicting x[t], causal pairs are indices [t-w-1, t-1) -> count = w pairs ending at (x[t-2], x[t-1])
    ts = np.arange(ctx_len, end_t)
    hi = ts - 1
    lo = hi - w
    sx = cs_x[hi] - cs_x[lo]
    sy = cs_y[hi] - cs_y[lo]
    sxx = cs_xx[hi] - cs_xx[lo]
    syy = cs_yy[hi] - cs_yy[lo]
    sxy = cs_xy[hi] - cs_xy[lo]

    mx = sx / w
    my = sy / w
    var_x = np.maximum(sxx / w - mx * mx, 0.0)
    cov_xy = sxy / w - mx * my
    phi = np.where(var_x > 1e-12, np.clip(cov_xy / (var_x + 1e-12), -0.99, 0.99), 0.0)
    intercept = my - phi * mx
    # Residual variance on the w training pairs
    rss = np.maximum(
        (syy - 2.0 * phi * sxy - 2.0 * intercept * sy
         + (phi * phi) * sxx + 2.0 * phi * intercept * sx + w * intercept * intercept) / max(w - 2, 1),
        0.0,
    )
    sigma = np.sqrt(rss)
    pred = intercept + phi * x64[ts - 1]
    q50[:] = pred.astype(np.float32)
    q10[:] = (pred - z90 * sigma).astype(np.float32)
    q90[:] = (pred + z90 * sigma).astype(np.float32)
    return x[ctx_len:end_t].astype(np.float32), y[ctx_len:end_t].astype(np.int8), q10, q50, q90


def run_robust_z(x: np.ndarray, y: np.ndarray, ctx_len: int = 256, horizon: int = 32):
    """Exact 1-step-ahead causal rolling median & 1.4826*MAD quantile baseline (window=64)."""
    from numpy.lib.stride_tricks import sliding_window_view
    T, D = x.shape
    end_t = ctx_len + ((T - ctx_len) // horizon) * horizon
    w = 64
    z90 = 1.2815515655446004
    # windows[i] = x[ctx_len - w + i : ctx_len + i], causal strictly before t = ctx_len + i
    src = x[ctx_len - w : end_t - 1].astype(np.float32)
    win = sliding_window_view(src, window_shape=w, axis=0)  # (n_eval, D, w)
    med = np.median(win, axis=2)
    mad = 1.4826 * np.median(np.abs(win - med[:, :, None]), axis=2)
    q50 = med.astype(np.float32)
    q10 = (med - z90 * mad).astype(np.float32)
    q90 = (med + z90 * mad).astype(np.float32)
    return x[ctx_len:end_t].astype(np.float32), y[ctx_len:end_t].astype(np.int8), q10, q50, q90


def run_backbone(backbone: str, ctx_len: int = 256, horizon: int = 32, machines_filter: List[str] | None = None) -> None:
    out_dir = OUT_ROOT / backbone
    out_dir.mkdir(parents=True, exist_ok=True)
    files = sorted((SMD_ROOT / "test").glob("*.txt"))
    if machines_filter:
        files = [f for f in files if f.stem in machines_filter]

    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    pipe = None
    tfm = None
    mf = None

    if backbone in ("chronos_bolt_tiny", "chronos_bolt_small"):
        from chronos import BaseChronosPipeline
        slug = "amazon__chronos-bolt-tiny" if backbone == "chronos_bolt_tiny" else "amazon__chronos-bolt-small"
        pipe = BaseChronosPipeline.from_pretrained(str(MODEL_CACHE / slug), device_map="cuda", torch_dtype=dtype)
    elif backbone in ("chronos_2_uni", "chronos_2_mv"):
        from chronos import Chronos2Pipeline
        pipe = Chronos2Pipeline.from_pretrained(str(MODEL_CACHE / "amazon__chronos-2"), device_map="cuda", torch_dtype=dtype)
    elif backbone == "timesfm_25":
        import huggingface_hub
        if "paper_url" not in inspect.signature(huggingface_hub.ModelHubMixin.__init_subclass__).parameters:
            _orig = huggingface_hub.ModelHubMixin.__init_subclass__.__func__
            @classmethod
            def _patched(cls, *args, **kwargs):
                kwargs.pop("paper_url", None)
                return _orig(cls, *args, **kwargs)
            huggingface_hub.ModelHubMixin.__init_subclass__ = _patched
        import timesfm
        tfm = timesfm.TimesFM_2p5_200M_torch.from_pretrained(str(MODEL_CACHE / "google__timesfm-2.5-200m-pytorch"), local_files_only=True)
        tfm.compile(timesfm.ForecastConfig(
            max_context=ctx_len, max_horizon=horizon, normalize_inputs=True, per_core_batch_size=512,
            use_continuous_quantile_head=True, force_flip_invariance=False, infer_is_positive=False, fix_quantile_crossing=True,
        ))
    elif backbone == "moirai_small":
        if "jax" not in sys.modules:
            jm = types.ModuleType("jax"); jm.Array = type("Array", (), {})
            jt = types.ModuleType("jax.tree_util"); jt.PyTreeDef = object
            jm.tree_util = jt; sys.modules["jax"] = jm; sys.modules["jax.tree_util"] = jt
        from uni2ts.model.moirai import MoiraiForecast, MoiraiModule
        mod = MoiraiModule.from_pretrained(str(MODEL_CACHE / "Salesforce__moirai-1.1-R-small"), local_files_only=True)
        mf = MoiraiForecast(
            module=mod, prediction_length=horizon, context_length=ctx_len, patch_size=16,
            num_samples=50, target_dim=1, feat_dynamic_real_dim=0, past_feat_dynamic_real_dim=0,
        ).to("cuda").eval()
    elif backbone not in ("local_ar1", "robust_z"):
        raise ValueError(f"Unknown backbone: {backbone}")

    t_all = time.perf_counter()
    timings = {}
    for idx, f in enumerate(files, 1):
        dest = out_dir / f"{f.stem}.npz"
        if dest.exists():
            print(f"[{backbone}] ({idx}/{len(files)}) {f.stem} SKIP (cached)", flush=True)
            continue
        t0 = time.perf_counter()
        x, y = load_machine(f)
        if backbone == "local_ar1":
            y_true, y_label, q10, q50, q90 = run_local_ar1(x, y, ctx_len=ctx_len, horizon=horizon)
        elif backbone == "robust_z":
            y_true, y_label, q10, q50, q90 = run_robust_z(x, y, ctx_len=ctx_len, horizon=horizon)
        else:
            starts, ctxs_3d, y_true, y_label = build_block_windows(x, y, ctx_len=ctx_len, horizon=horizon)
            n_win, D, L = ctxs_3d.shape
            ctxs_2d = ctxs_3d.reshape(n_win * D, L)
            if backbone in ("chronos_bolt_tiny", "chronos_bolt_small"):
                bs = 1024 if backbone == "chronos_bolt_tiny" else 512
                outs = []
                with torch.inference_mode():
                    for i in range(0, len(ctxs_2d), bs):
                        q, _ = pipe.predict_quantiles(torch.from_numpy(ctxs_2d[i:i+bs]), prediction_length=horizon, quantile_levels=[0.1, 0.5, 0.9])
                        outs.append(q.cpu().float().numpy())
                q10, q50, q90 = reshape_uni_to_series(np.concatenate(outs, axis=0), n_win, D, horizon)
            elif backbone == "chronos_2_uni":
                outs = []
                with torch.inference_mode():
                    for i in range(0, len(ctxs_2d), 512):
                        q_list, _ = pipe.predict_quantiles(ctxs_2d[i:i+512, None, :], prediction_length=horizon, quantile_levels=[0.1, 0.5, 0.9], batch_size=512)
                        outs.append(torch.stack([q[0] for q in q_list], dim=0).cpu().float().numpy())
                q10, q50, q90 = reshape_uni_to_series(np.concatenate(outs, axis=0), n_win, D, horizon)
            elif backbone == "chronos_2_mv":
                outs = []
                with torch.inference_mode():
                    for i in range(0, n_win, 16):
                        q_list, _ = pipe.predict_quantiles(ctxs_3d[i:i+16], prediction_length=horizon, quantile_levels=[0.1, 0.5, 0.9], batch_size=16)
                        outs.append(torch.stack(q_list, dim=0).cpu().float().numpy())
                q10, q50, q90 = reshape_mv_to_series(np.concatenate(outs, axis=0), n_win, D, horizon)
            elif backbone == "timesfm_25":
                _, q_full = tfm.forecast(horizon=horizon, inputs=[ctxs_2d[i] for i in range(len(ctxs_2d))])
                q_tfm = np.asarray(q_full[:len(ctxs_2d), :, :][:, :, [1, 5, 9]], dtype=np.float32)
                q10, q50, q90 = reshape_uni_to_series(q_tfm, n_win, D, horizon)
            elif backbone == "moirai_small":
                outs = []
                with torch.no_grad():
                    for i in range(0, len(ctxs_2d), 256):
                        torch.manual_seed(20261207 + i)
                        torch.cuda.manual_seed_all(20261207 + i)
                        ct = torch.from_numpy(ctxs_2d[i:i+256]).to("cuda")
                        s = mf(
                            past_target=ct.unsqueeze(-1),
                            past_observed_target=torch.ones_like(ct, dtype=torch.bool).unsqueeze(-1),
                            past_is_pad=torch.zeros_like(ct, dtype=torch.bool),
                        )
                        s_np = s.cpu().float().numpy()
                        if s_np.ndim == 4:
                            s_np = s_np[:, :, :, 0]
                        outs.append(np.quantile(s_np, [0.1, 0.5, 0.9], axis=1).transpose(1, 2, 0).astype(np.float32))
                q10, q50, q90 = reshape_uni_to_series(np.concatenate(outs, axis=0), n_win, D, horizon)

        # Enforce monotonicity (prevent minor floating quantile crossing)
        q10_c = np.minimum(q10, q50)
        q90_c = np.maximum(q90, q50)
        assert not np.isnan(q10_c).any() and not np.isnan(q50).any() and not np.isnan(q90_c).any(), f"NaN in {backbone}/{f.stem}"
        tmp = dest.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, y_true=y_true, y_label=y_label, q10=q10_c, q50=q50, q90=q90_c)
        tmp.replace(dest)
        dt = time.perf_counter() - t0
        timings[f.stem] = round(dt, 2)
        print(f"[{backbone}] ({idx}/{len(files)}) {f.stem} T_eval={y_true.shape[0]} time={dt:.2f}s", flush=True)

    meta = {
        "backbone": backbone,
        "ctx_len": ctx_len,
        "horizon": horizon,
        "n_machines": len(files),
        "total_seconds": round(time.perf_counter() - t_all, 2),
        "per_machine_seconds": timings,
    }
    (out_dir / "_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[{backbone}] DONE in {meta['total_seconds']}s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", required=True)
    ap.add_argument("--ctx-len", type=int, default=256)
    ap.add_argument("--horizon", type=int, default=32)
    ap.add_argument("--machines", nargs="*", default=None)
    args = ap.parse_args()
    run_backbone(args.backbone, ctx_len=args.ctx_len, horizon=args.horizon, machines_filter=args.machines)


if __name__ == "__main__":
    main()
