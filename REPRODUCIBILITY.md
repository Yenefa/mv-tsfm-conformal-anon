# Reproducibility notes

1. **Environment**: Python 3.11 with the pinned packages in `requirements.txt`; a CUDA GPU is required for forecast caching and for the CUDA code path of the rolling-quantile routine (a transparent CPU fallback is used for short series).
2. **Data**: the Server Machine Dataset (SMD) with its `test/` and `test_label/` directories; set `MVTSFM_SMD_ROOT` accordingly.
3. **Checkpoints**: `amazon/chronos-bolt-tiny`, `amazon/chronos-bolt-small`, `amazon/chronos-2`, `Salesforce/moirai-1.1-R-small`, `google/timesfm-2.5-200m-pytorch`, downloaded into `MVTSFM_MODEL_CACHE`.
4. **Forecast caches** (`forecast_cache/`, ~2 GB) are not shipped; regenerate them with `src/cache_forecasts.py` before running the evaluation suite. The evaluation itself is deterministic given the caches.
5. **Evaluation** covers 24 configurations: 8 primary backbones, 8 heterogeneous-unit stress tests, 4 window sizes, 2 strict-$\alpha$ budgets and 2 score definitions, each over all 28 machines.
6. **Statistics**: paired Wilcoxon signed-rank tests with Holm-Bonferroni correction over 14 pre-specified comparisons, plus 10,000-resample paired bootstrap confidence intervals.
7. **Manuscript**: `python src/build_and_audit_paper.py` compiles `paper/main.tex` (5 passes, BibTeX) and runs the QA gates (no internal paths, no placeholder tokens, no undefined citations or references).
