"""Unit tests verifying causality, exact theoretical formulas, and zero-IQR safety."""
from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.aggregators import (
    calibrate_system_aci,
    calibrate_system_oc,
    causal_channel_stats,
    compute_system_scores_and_analytic_alarms,
    evaluate_predictions,
)


class TestAggregators(unittest.TestCase):
    def test_strict_causality(self) -> None:
        rng = np.random.default_rng(42)
        scores = rng.standard_normal((400, 10))
        stats1 = causal_channel_stats(scores, n_ch=64, seed=7)
        _, sc1 = compute_system_scores_and_analytic_alarms(stats1, n_ch=64, alpha=0.05)

        # Corrupt strictly future points after t=250; decisions up to t=250 must be bit-identical
        scores2 = scores.copy()
        scores2[251:] += 9999.0
        stats2 = causal_channel_stats(scores2, n_ch=64, seed=7)
        _, sc2 = compute_system_scores_and_analytic_alarms(stats2, n_ch=64, alpha=0.05)

        cut = 250 - 64 + 1  # inclusive index for t=250
        for name in ("max_wrex", "max_rank", "max_raw", "topk_wrex", "lse_wrex"):
            np.testing.assert_allclose(sc1[name][:cut], sc2[name][:cut], atol=0.0, rtol=0.0)

        al1, _ = calibrate_system_oc(sc1["max_wrex"], n_sys=100, alpha=0.05)
        al2, _ = calibrate_system_oc(sc2["max_wrex"], n_sys=100, alpha=0.05)
        cut_sys = cut - 100
        np.testing.assert_array_equal(al1[:cut_sys], al2[:cut_sys])

    def test_bonferroni_exact_collapse_below_barrier(self) -> None:
        rng = np.random.default_rng(123)
        D, N, alpha = 38, 200, 0.05
        scores = rng.standard_normal((600, D))
        scores[300:350, 0] += 1000.0  # infinite-SNR sparse anomaly
        stats = causal_channel_stats(scores, n_ch=N, seed=1)
        an, _ = compute_system_scores_and_analytic_alarms(stats, n_ch=N, alpha=alpha)
        # Since N=200 < 759, deterministic Bonferroni must NEVER fire
        self.assertEqual(int(an["bonf_det"].sum()), 0)

    def test_cct_flat_channel_anti_cancellation(self) -> None:
        rng = np.random.default_rng(99)
        D, N, alpha = 38, 200, 0.05
        scores = rng.standard_normal((600, D))
        scores[:, 28:] = 0.0  # 10 flat channels
        scores[400:420, 0] += 500.0  # single-channel huge anomaly
        stats = causal_channel_stats(scores, n_ch=N, seed=2)
        an, _ = compute_system_scores_and_analytic_alarms(stats, n_ch=N, alpha=alpha)
        # Raw CCT and symmetrically clipped CCT fail completely under 10 flat channels
        self.assertEqual(int(an["cct_raw"][200:220].sum()), 0)
        self.assertEqual(int(an["cct_clip"][200:220].sum()), 0)

    def test_zero_iqr_glitch_boundedness_wrex_vs_eps(self) -> None:
        rng = np.random.default_rng(2026)
        D, N = 38, 100
        scores = np.abs(rng.standard_normal((800, D)))
        scores[:, 28:] = 0.0  # 10 zero-IQR channels
        scores[250, 30] = 0.5
        stats = causal_channel_stats(scores, n_ch=N, seed=3)
        _, sc = compute_system_scores_and_analytic_alarms(stats, n_ch=N, alpha=0.05, tau=3.0)
        self.assertGreater(float(np.max(sc["max_rex_eps"])), 1e7)
        self.assertLess(float(np.max(sc["max_wrex"])), math.log(N + 1) + 3.0 + 1e-9)

    def test_exact_positive_scale_invariance(self) -> None:
        rng = np.random.default_rng(314)
        scores = np.abs(rng.standard_normal((400, 12))) + 0.01
        pw = np.abs(rng.standard_normal((400, 12))) * 0.5 + 0.05
        # Include strictly degenerate zero-spread / zero-width flat channels AND a sudden glitch!
        scores[:, 10:] = 0.0
        pw[:, 10:] = 0.0
        scores[250, 10] = 0.5
        # Arbitrary positive physical-unit rescaling across 6 orders of magnitude!
        scales = 10.0 ** rng.uniform(-2.0, 4.0, size=(1, 12))
        st1 = causal_channel_stats(scores, n_ch=64, seed=9, pred_width=pw)
        st2 = causal_channel_stats(scores * scales, n_ch=64, seed=9, pred_width=pw * scales)
        an1, sc1 = compute_system_scores_and_analytic_alarms(st1, n_ch=64, alpha=0.05)
        an2, sc2 = compute_system_scores_and_analytic_alarms(st2, n_ch=64, alpha=0.05)
        for name in ("max_wrex", "topk_wrex", "max_lrex", "topk_lrex", "lse_wrex", "max_robustz", "max_rank"):
            np.testing.assert_allclose(sc1[name], sc2[name], rtol=1e-12, atol=1e-12)
        for name in ("bonf_det", "bonf_rand", "fisher", "cct_raw", "cct_clip", "cct_midflat", "hmp"):
            np.testing.assert_array_equal(an1[name], an2[name])

    def test_aci_long_run_coverage_bound(self) -> None:
        rng = np.random.default_rng(7)
        # Non-stationary drifting score
        t = np.arange(3000, dtype=np.float64)
        s = rng.standard_normal(3000) + 0.005 * t
        al, _ = calibrate_system_aci(s, n_sys=100, alpha=0.05, gamma=0.01)
        emp_err = float(np.mean(al))
        # Exact Gibbs & Candes (2021) Proposition 4.1 bound for unclipped ACI:
        bound = (max(0.05, 0.95) + 0.01) / (0.01 * len(al))
        self.assertLessEqual(abs(emp_err - 0.05), bound + 1e-12)

    def test_evaluate_predictions_no_pa_inflation(self) -> None:
        y = np.zeros(20, dtype=np.int8)
        y[5:15] = 1  # one 10-point anomaly event
        a = np.zeros(20, dtype=bool)
        a[5] = True  # single alarm inside the 10-point event
        m = evaluate_predictions(y, a)
        self.assertAlmostEqual(m["far"], 0.0)
        self.assertAlmostEqual(m["point_recall"], 0.1)  # NOT point-adjusted to 1.0!
        self.assertAlmostEqual(m["event_recall"], 1.0)
        self.assertAlmostEqual(m["event_precision"], 1.0)
        self.assertAlmostEqual(m["event_f1"], 1.0)


if __name__ == "__main__":
    unittest.main()
