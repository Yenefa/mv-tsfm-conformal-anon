"""Winsorisation-cap (tau) ablation for Max-WREx on all 28 SMD machines.

Rationale: the winsorisation cap tau bounds the anomaly signal of Max-WREx at
log(N_ch+1) + tau, while Max-LREx (log-damped, unbounded) and Max-RobustZ are not
capped. This ablation quantifies the recall/FAR trade-off across tau on real data.

Reuses the exact primary evaluation path (src.run_smd_eval.eval_one_machine) so that
every metric, threshold diagnostic and calibration routine is identical to the main
benchmark; only tau changes.
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.run_smd_eval import CACHE_ROOT, RES_ROOT, aggregate_across_machines, eval_one_machine

BACKBONES = ["chronos_bolt_small", "timesfm_25"]
TAUS = [1.0, 3.0, 10.0, math.inf]
OUT_PATH = RES_ROOT / "tau_ablation_smd.json"
KEEP = [
    "max_wrex_oc", "max_wrex_aci", "topk_wrex_oc", "max_lrex_oc", "max_robustz_oc",
    "max_raw_oc", "max_rex_eps_oc", "bonf_det", "hmp", "max_rank_strict_oc",
]


def tau_key(t: float) -> str:
    return "inf" if math.isinf(t) else f"{t:g}"


def main() -> None:
    t0 = time.perf_counter()
    payload: Dict = {"n_ch": 200, "n_sys": 200, "alpha": 0.05, "score_mode": "cqr_signed", "backbones": {}}
    for bb in BACKBONES:
        files = sorted((CACHE_ROOT / bb).glob("machine-*.npz"))
        assert len(files) == 28, f"{bb}: expected 28 cached machines, found {len(files)}"
        entry: Dict = {"taus": {}, "per_machine": {}}
        for tau in TAUS:
            rows: List[Dict] = [eval_one_machine(f, n_ch=200, n_sys=200, alpha=0.05, score_mode="cqr_signed", tau=tau) for f in files]
            summary = aggregate_across_machines(rows)
            entry["taus"][tau_key(tau)] = {
                "tau": None if math.isinf(tau) else tau,
                "summary": {m: summary[m] for m in KEEP if m in summary},
                "diagnostics": {
                    "mean_p_sat_emp": round(float(np.mean([r["p_sat_emp"] for r in rows])), 5),
                    "mean_flat_frac": round(float(np.mean([r["mean_flat_frac"] for r in rows])), 4),
                    "median_max_wrex_thr": round(float(np.median([r["max_wrex_oc_med_thr"] for r in rows])), 3),
                    "max_max_wrex_p95_thr": round(float(np.max([r["max_wrex_oc_p95_thr"] for r in rows])), 3),
                    "total_eval_events": int(sum(r["n_events"] for r in rows)),
                    "total_eval_timesteps": int(sum(r["T_eval"] for r in rows)),
                },
            }
            entry["per_machine"][tau_key(tau)] = {
                m: {
                    "far": [round(r["metrics"][m]["far"], 6) for r in rows],
                    "point_f1": [round(r["metrics"][m]["point_f1"], 6) for r in rows],
                    "event_recall": [round(r["metrics"][m]["event_recall"], 6) for r in rows],
                    "event_f1": [round(r["metrics"][m]["event_f1"], 6) for r in rows],
                    "med_threshold": [round(r["metrics"][m]["med_threshold"], 6) if r["metrics"][m].get("med_threshold") is not None else None for r in rows],
                }
                for m in KEEP if m in rows[0]["metrics"]
            }
            entry["machines"] = [r["machine"] for r in rows]
            s = entry["taus"][tau_key(tau)]["summary"]
            print(
                f"[tau-ablation] {bb} tau={tau_key(tau):>4s} | "
                f"WREx-OC FAR={s['max_wrex_oc']['far_mean']:.4f} EvRec={s['max_wrex_oc']['event_recall_mean']:.4f} "
                f"PtF1={s['max_wrex_oc']['point_f1_mean']:.4f} | "
                f"WREx-ACI FAR={s['max_wrex_aci']['far_mean']:.4f} EvRec={s['max_wrex_aci']['event_recall_mean']:.4f}",
                flush=True,
            )
        payload["backbones"][bb] = entry
    payload["elapsed_seconds"] = round(time.perf_counter() - t0, 2)
    OUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"TAU ABLATION DONE in {payload['elapsed_seconds']}s -> {OUT_PATH}")


if __name__ == "__main__":
    main()