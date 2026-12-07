"""Quick GPU speed & API smoke benchmark for cached TSFMs on 1 SMD machine (38 channels)."""
from __future__ import annotations

import inspect
import sys
import time
import types
from pathlib import Path
import numpy as np
import torch

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.paths import MODEL_CACHE, SMD_ROOT

CACHE = MODEL_CACHE
SMD_M1 = SMD_ROOT / "test" / "machine-1-1.txt"


def build_block_windows(x: np.ndarray, ctx_len: int = 256, horizon: int = 32):
    # x: (T, D)
    T, D = x.shape
    starts = list(range(ctx_len, T - horizon + 1, horizon))
    # contexts shape: (n_win, D, ctx_len)
    ctxs = np.stack([x[s - ctx_len : s].T for s in starts], axis=0).astype(np.float32)
    return starts, ctxs


def main() -> None:
    x = np.loadtxt(SMD_M1, delimiter=",", dtype=np.float32)
    starts, ctxs_3d = build_block_windows(x, ctx_len=256, horizon=32)
    n_win, D, L = ctxs_3d.shape
    ctxs_2d = ctxs_3d.reshape(n_win * D, L)
    print(f"machine-1-1: T={x.shape[0]}, D={D}, n_win={n_win}, total_uni_windows={ctxs_2d.shape[0]}")

    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

    # 1. Chronos-Bolt-Tiny
    from chronos import BaseChronosPipeline
    t0 = time.perf_counter()
    pipe = BaseChronosPipeline.from_pretrained(str(CACHE / "amazon__chronos-bolt-tiny"), device_map="cuda", torch_dtype=dtype)
    outs = []
    with torch.inference_mode():
        for i in range(0, len(ctxs_2d), 1024):
            q, _ = pipe.predict_quantiles(torch.from_numpy(ctxs_2d[i:i+1024]), prediction_length=32, quantile_levels=[0.1, 0.5, 0.9])
            outs.append(q.cpu().float().numpy())
    arr = np.concatenate(outs, axis=0)
    print(f"[Chronos-Bolt-Tiny]  shape={arr.shape}  time={time.perf_counter()-t0:.2f}s  nan={np.isnan(arr).sum()}")
    del pipe; torch.cuda.empty_cache()

    # 2. Chronos-Bolt-Small
    t0 = time.perf_counter()
    pipe = BaseChronosPipeline.from_pretrained(str(CACHE / "amazon__chronos-bolt-small"), device_map="cuda", torch_dtype=dtype)
    outs = []
    with torch.inference_mode():
        for i in range(0, len(ctxs_2d), 512):
            q, _ = pipe.predict_quantiles(torch.from_numpy(ctxs_2d[i:i+512]), prediction_length=32, quantile_levels=[0.1, 0.5, 0.9])
            outs.append(q.cpu().float().numpy())
    arr = np.concatenate(outs, axis=0)
    print(f"[Chronos-Bolt-Small] shape={arr.shape}  time={time.perf_counter()-t0:.2f}s  nan={np.isnan(arr).sum()}")
    del pipe; torch.cuda.empty_cache()

    # 3. Chronos-2 (Univariate vs Native Multivariate Group-Attention!)
    from chronos import Chronos2Pipeline
    t0 = time.perf_counter()
    pipe2 = Chronos2Pipeline.from_pretrained(str(CACHE / "amazon__chronos-2"), device_map="cuda", torch_dtype=dtype)
    # Test native multivariate: pass batch of (B, D=38, L=256)
    outs_mv = []
    with torch.inference_mode():
        for i in range(0, n_win, 16):
            q_list, _ = pipe2.predict_quantiles(ctxs_3d[i:i+16], prediction_length=32, quantile_levels=[0.1, 0.5, 0.9], batch_size=16)
            # each q in q_list is (D, H, Q)
            outs_mv.append(torch.stack(q_list, dim=0).cpu().float().numpy())
    arr_mv = np.concatenate(outs_mv, axis=0)
    print(f"[Chronos-2 MV-Group] shape={arr_mv.shape}  time={time.perf_counter()-t0:.2f}s  nan={np.isnan(arr_mv).sum()}")

    t0 = time.perf_counter()
    outs_u = []
    with torch.inference_mode():
        for i in range(0, len(ctxs_2d), 512):
            q_list, _ = pipe2.predict_quantiles(ctxs_2d[i:i+512, None, :], prediction_length=32, quantile_levels=[0.1, 0.5, 0.9], batch_size=512)
            outs_u.append(torch.stack([q[0] for q in q_list], dim=0).cpu().float().numpy())
    arr_u = np.concatenate(outs_u, axis=0)
    print(f"[Chronos-2 Univar]   shape={arr_u.shape}  time={time.perf_counter()-t0:.2f}s  nan={np.isnan(arr_u).sum()}")
    del pipe2; torch.cuda.empty_cache()

    # 4. TimesFM-2.5-200M
    import huggingface_hub
    if "paper_url" not in inspect.signature(huggingface_hub.ModelHubMixin.__init_subclass__).parameters:
        _orig = huggingface_hub.ModelHubMixin.__init_subclass__.__func__
        @classmethod
        def _patched(cls, *args, **kwargs):
            kwargs.pop("paper_url", None)
            return _orig(cls, *args, **kwargs)
        huggingface_hub.ModelHubMixin.__init_subclass__ = _patched
    import timesfm
    t0 = time.perf_counter()
    tfm = timesfm.TimesFM_2p5_200M_torch.from_pretrained(str(CACHE / "google__timesfm-2.5-200m-pytorch"), local_files_only=True)
    tfm.compile(timesfm.ForecastConfig(
        max_context=256, max_horizon=32, normalize_inputs=True, per_core_batch_size=512,
        use_continuous_quantile_head=True, force_flip_invariance=False, infer_is_positive=False, fix_quantile_crossing=True,
    ))
    _, q_full = tfm.forecast(horizon=32, inputs=[ctxs_2d[i] for i in range(len(ctxs_2d))])
    q_tfm = np.asarray(q_full[:len(ctxs_2d), :, :][:, :, [1, 5, 9]], dtype=np.float32)
    print(f"[TimesFM-2.5-200M]   shape={q_tfm.shape}  time={time.perf_counter()-t0:.2f}s  nan={np.isnan(q_tfm).sum()}")
    del tfm; torch.cuda.empty_cache()

    # 5. Moirai-1.1-R-small (subset test of 2000 windows to estimate time)
    if "jax" not in sys.modules:
        jm = types.ModuleType("jax"); jm.Array = type("Array", (), {})
        jt = types.ModuleType("jax.tree_util"); jt.PyTreeDef = object
        jm.tree_util = jt; sys.modules["jax"] = jm; sys.modules["jax.tree_util"] = jt
    from uni2ts.model.moirai import MoiraiForecast, MoiraiModule
    t0 = time.perf_counter()
    mod = MoiraiModule.from_pretrained(str(CACHE / "Salesforce__moirai-1.1-R-small"), local_files_only=True)
    mf = MoiraiForecast(module=mod, prediction_length=32, context_length=256, patch_size=16, num_samples=50, target_dim=1, feat_dynamic_real_dim=0, past_feat_dynamic_real_dim=0).to("cuda").eval()
    sub = ctxs_2d[:2048]
    with torch.no_grad():
        outs_m = []
        for i in range(0, len(sub), 256):
            ct = torch.from_numpy(sub[i:i+256]).to("cuda")
            s = mf(past_target=ct.unsqueeze(-1), past_observed_target=torch.ones_like(ct, dtype=torch.bool).unsqueeze(-1), past_is_pad=torch.zeros_like(ct, dtype=torch.bool))
            s_np = s.cpu().float().numpy()
            if s_np.ndim == 4: s_np = s_np[:, :, :, 0]
            outs_m.append(np.quantile(s_np, [0.1, 0.5, 0.9], axis=1).transpose(1, 2, 0))
    arr_m = np.concatenate(outs_m, axis=0)
    est_full = (time.perf_counter() - t0) * (len(ctxs_2d) / len(sub))
    print(f"[Moirai-1.1-R-Small] 2048-win shape={arr_m.shape}  time={time.perf_counter()-t0:.2f}s (est full m1={est_full:.1f}s)  nan={np.isnan(arr_m).sum()}")


if __name__ == "__main__":
    main()
