# Finite-Window Barriers in Multi-Channel Conformal Anomaly Detection with Zero-Shot Time-Series Foundation Models

Anonymised reproducibility package accompanying the manuscript of the same title.

This repository contains every script, unit test, machine-level result file and manuscript source used to produce the results reported in the paper. It contains **no author-identifying information**; the forecast caches (~2 GB of cached quantile forecasts) are excluded and can be regenerated with step 4 below.

## What the paper shows

Aggregating $D$ channel-wise conformal nonconformity scores into one calibrated system-level alarm under finite causal rolling windows exposes three structural failure modes: (i) an $\Omega(D/\alpha)$ granularity barrier for marginal $p$-value combiners plus a flat-channel anti-cancellation trap in the Cauchy Combination Test, (ii) exact binomial ceiling saturation of two-stage discrete `Max-Rank` scores, and (iii) threshold hijacking of naive $\epsilon$-scaled tail excess on zero-IQR channels. The package implements scale-invariant Winsorized / Log-Damped Rank-Excess aggregators (`Max-WREx`, `Max-LREx`) calibrated by system-level Online Conformal or Adaptive Conformal Inference, and reproduces the 28-machine × 8-forecaster benchmark on the Server Machine Dataset.

## Requirements

- Python 3.11, CUDA-capable GPU (the runs reported used an NVIDIA RTX 4060 Laptop, CUDA 12.1).
- Packages pinned in `requirements.txt`.
- TeX Live (only needed to rebuild the manuscript PDF).
- The Server Machine Dataset (SMD) and the open-weight checkpoints listed in the paper.

## Configuration (required before running anything)

All external resources are read from environment variables:

```bash
export MVTSFM_SMD_ROOT=/path/to/smd            # contains test/ and test_label/
export MVTSFM_MODEL_CACHE=/path/to/models      # local Hugging Face checkpoint cache
export MVTSFM_TEXBIN=/path/to/texlive/bin/windows   # only for the paper build
```

Internal locations default to `forecast_cache/`, `results/`, `paper/` and `literature/` inside this repository and can be overridden with `MVTSFM_CACHE_ROOT`, `MVTSFM_RES_ROOT`, `MVTSFM_PAPER_ROOT`, `MVTSFM_LIT_ROOT`.

## Reproduction order

```bash
python -m unittest discover -s tests -v          # 7 unit tests
python src/profile_smd.py                        # SMD structural profiling
python src/verify_theory.py                      # synthetic verification T1-T4 (incl. tau variants)
for bb in chronos_bolt_tiny chronos_bolt_small chronos_2_uni chronos_2_mv moirai_small timesfm_25 local_ar1 robust_z; do
  python src/cache_forecasts.py --backbone $bb   # strictly causal quantile caching (GPU, slow)
done
python src/run_h1_sensitivity.py                 # exact H=1 vs H=32 on all 28 machines
python src/run_all_evals.py                      # 24-configuration benchmark suite
python src/run_tau_ablation.py                   # winsorisation-cap ablation
python src/analyze_stats.py                      # statistics + LaTeX tables
python src/plot_figures.py                       # vector figures
python src/build_and_audit_paper.py              # compile the manuscript + QA gates
```

## Layout

```text
src/           pipeline (paths.py centralises every location)
tests/         7 unit tests (causality, barriers, scale invariance, ACI bound, unadjusted metrics)
results/       machine-level JSON outputs, stats_summary.json, tau_ablation_smd.json
evidence/      sandboxed independent-verification records
literature/    citation metadata and BibTeX builder
paper/         manuscript sources, generated tables, vector figures, supplementary material
```

## Notes

- All metrics are unadjusted; no point-adjusted F1 is used anywhere.
- The evaluation code is deterministic given the cached forecasts and the seeds in the scripts.
- `paper/main.pdf` is the 25-page main manuscript; `paper/supplementary.pdf` is the Supplementary Information (Fig. S1, Fig. S2, Table S1).
