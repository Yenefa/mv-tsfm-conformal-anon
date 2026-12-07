"""Profile all 28 SMD server machines: lengths, events, flat/quantized channels, correlation & kurtosis."""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.paths import RES_ROOT, SMD_ROOT

OUT_PATH = RES_ROOT / "smd_profile.json"
OUT_PATH.parent.mkdir(parents=True, exist_ok=True)


def count_events(y: np.ndarray) -> list[tuple[int, int]]:
    y = (y > 0).astype(int)
    events = []
    in_ev = False
    start = 0
    for i, v in enumerate(y):
        if v == 1 and not in_ev:
            start = i
            in_ev = True
        elif v == 0 and in_ev:
            events.append((start, i))
            in_ev = False
    if in_ev:
        events.append((start, len(y)))
    return events


def main() -> None:
    machines = []
    for f in sorted((SMD_ROOT / "test").glob("*.txt")):
        x = np.loadtxt(f, delimiter=",", dtype=np.float64)
        y = np.loadtxt(SMD_ROOT / "test_label" / f.name, dtype=np.int32)
        T, D = x.shape
        events = count_events(y)
        stds = np.std(x, axis=0)
        q25, q75 = np.percentile(x, [25, 75], axis=0)
        iqrs = q75 - q25
        n_const = int(np.sum(stds < 1e-10))
        n_zero_iqr = int(np.sum(iqrs < 1e-10))
        # Unique values per channel (quantization check)
        n_low_card = int(sum(len(np.unique(x[:, d])) <= 10 for d in range(D)))
        # Correlation matrix over non-constant channels (normal timesteps)
        x_norm = x[y == 0]
        active = np.std(x_norm, axis=0) > 1e-10
        if np.sum(active) >= 2:
            corr = np.corrcoef(x_norm[:, active], rowvar=False)
            corr = np.nan_to_num(corr, nan=0.0)
            abs_off = np.abs(corr[np.triu_indices(corr.shape[0], k=1)])
            mean_abs_corr = float(np.mean(abs_off))
            frac_high_corr = float(np.mean(abs_off >= 0.5))
            eigvals = np.maximum(np.linalg.eigvalsh(corr), 0.0)
            # Participation ratio (effective number of independent channels)
            d_eff = float((eigvals.sum() ** 2) / (np.sum(eigvals ** 2) + 1e-12))
            # Excess kurtosis on first differences of normal segments
            diffs = np.diff(x_norm[:, active], axis=0)
            dstd = np.std(diffs, axis=0)
            valid_d = dstd > 1e-10
            if np.any(valid_d):
                z = (diffs[:, valid_d] - np.mean(diffs[:, valid_d], axis=0)) / dstd[valid_d]
                kurt = np.mean(z ** 4, axis=0) - 3.0
                med_kurt = float(np.median(kurt))
                max_kurt = float(np.max(kurt))
            else:
                med_kurt, max_kurt = 0.0, 0.0
        else:
            mean_abs_corr = frac_high_corr = d_eff = med_kurt = max_kurt = 0.0

        machines.append({
            "machine": f.stem,
            "T": int(T),
            "D": int(D),
            "anom_points": int(y.sum()),
            "anom_rate": round(float(y.mean()), 5),
            "n_events": len(events),
            "median_event_len": float(np.median([e - s for s, e in events])) if events else 0.0,
            "n_const_channels": n_const,
            "n_zero_iqr_channels": n_zero_iqr,
            "n_low_card_channels": n_low_card,
            "n_active_normal_channels": int(np.sum(active)),
            "mean_abs_corr": round(mean_abs_corr, 4),
            "frac_corr_ge_0_5": round(frac_high_corr, 4),
            "d_eff_participation_ratio": round(d_eff, 2),
            "median_diff_excess_kurtosis": round(med_kurt, 2),
            "max_diff_excess_kurtosis": round(max_kurt, 2),
        })

    summary = {
        "n_machines": len(machines),
        "total_timesteps": sum(m["T"] for m in machines),
        "total_anom_points": sum(m["anom_points"] for m in machines),
        "total_events": sum(m["n_events"] for m in machines),
        "mean_const_channels": round(float(np.mean([m["n_const_channels"] for m in machines])), 2),
        "mean_zero_iqr_channels": round(float(np.mean([m["n_zero_iqr_channels"] for m in machines])), 2),
        "mean_low_card_channels": round(float(np.mean([m["n_low_card_channels"] for m in machines])), 2),
        "mean_d_eff": round(float(np.mean([m["d_eff_participation_ratio"] for m in machines])), 2),
        "mean_abs_corr": round(float(np.mean([m["mean_abs_corr"] for m in machines])), 4),
        "median_of_median_diff_kurtosis": round(float(np.median([m["median_diff_excess_kurtosis"] for m in machines])), 2),
        "median_of_max_diff_kurtosis": round(float(np.median([m["max_diff_excess_kurtosis"] for m in machines])), 2),
        "machines": machines,
    }
    OUT_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "machines"}, indent=2))


if __name__ == "__main__":
    main()
