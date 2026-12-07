"""Master evaluation runner (single-process CUDA-accelerated: ~15-25s per 28-machine config!)."""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.run_smd_eval import CACHE_ROOT, run_eval


def main() -> None:
    t0 = time.perf_counter()
    backbones = [
        b for b in [
            "chronos_bolt_tiny",
            "chronos_bolt_small",
            "chronos_2_uni",
            "chronos_2_mv",
            "moirai_small",
            "timesfm_25",
            "local_ar1",
            "robust_z",
        ]
        if len(list((CACHE_ROOT / b).glob("machine-*.npz"))) == 28
    ]
    print(f"Found {len(backbones)} complete 28-machine cached backbones: {backbones}", flush=True)

    jobs = []
    # 1. Primary grid (all 8 backbones)
    for bb in backbones:
        jobs.append((bb, 200, 200, 0.05, "cqr_signed", "v2", False))
    # 2. Heterogeneous physical-unit stress test (10^[-2, 4])
    for bb in backbones:
            jobs.append((bb, 200, 200, 0.05, "cqr_signed", "hetero", True))
    # 3. Window-size phase transition sweep on Chronos-Bolt-Small
    for n_ch in (50, 100, 400, 800):
        jobs.append(("chronos_bolt_small", n_ch, 200, 0.05, "cqr_signed", "v2", False))
    # 4. Strict alpha = 0.01 budget (D/alpha = 3800)
    jobs.append(("chronos_bolt_small", 200, 200, 0.01, "cqr_signed", "v2", False))
    if "chronos_2_mv" in backbones:
        jobs.append(("chronos_2_mv", 200, 200, 0.01, "cqr_signed", "v2", False))
    # 5. Score-definition ablations
    jobs.append(("chronos_bolt_small", 200, 200, 0.05, "abs_err", "v2", False))
    jobs.append(("chronos_bolt_small", 200, 200, 0.05, "cqr_hinge", "v2", False))

    for idx, (bb, n_ch, n_sys, alpha, sm, tag, hetero) in enumerate(jobs, 1):
        print(f"\n=== [MASTER {idx}/{len(jobs)}] {bb} N={n_ch} a={alpha} {sm} hetero={hetero} ===", flush=True)
        run_eval(bb, n_ch=n_ch, n_sys=n_sys, alpha=alpha, score_mode=sm, tag=tag, hetero_units=hetero)

    print(f"\nALL {len(jobs)} EVALUATIONS COMPLETED in {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
