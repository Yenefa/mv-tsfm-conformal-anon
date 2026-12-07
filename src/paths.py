"""Central path configuration for the reproducibility package.

Internal roots default to locations inside the repository; external resources
(SMD data, model checkpoints, TeX binaries) are read from environment variables
with the defaults used for the runs reported in the paper. Override any of them
to run the pipeline on another machine:

    MVTSFM_ROOT          repository root (default: parent of src/)
    MVTSFM_CACHE_ROOT    cached forecast quantiles (default: ROOT/forecast_cache)
    MVTSFM_RES_ROOT      result JSONs (default: ROOT/results)
    MVTSFM_PAPER_ROOT    manuscript directory (default: ROOT/paper)
    MVTSFM_LIT_ROOT      literature metadata (default: ROOT/literature)
    MVTSFM_SMD_ROOT      Server Machine Dataset root (contains test/ and test_label/)
    MVTSFM_MODEL_CACHE   local Hugging Face checkpoint cache
    MVTSFM_TEXBIN        directory containing pdflatex.exe and bibtex.exe
"""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(os.environ.get("MVTSFM_ROOT", Path(__file__).resolve().parents[1]))
CACHE_ROOT = Path(os.environ.get("MVTSFM_CACHE_ROOT", ROOT / "forecast_cache"))
RES_ROOT = Path(os.environ.get("MVTSFM_RES_ROOT", ROOT / "results"))
PAPER_ROOT = Path(os.environ.get("MVTSFM_PAPER_ROOT", ROOT / "paper"))
FIG_ROOT = PAPER_ROOT / "figures"
LIT_ROOT = Path(os.environ.get("MVTSFM_LIT_ROOT", ROOT / "literature"))

def _required(name: str) -> Path:
    v = os.environ.get(name)
    if not v:
        raise RuntimeError(f"environment variable {name} must point to your local copy of that resource")
    return Path(v)


SMD_ROOT = _required("MVTSFM_SMD_ROOT")
MODEL_CACHE = _required("MVTSFM_MODEL_CACHE")
TEXBIN = _required("MVTSFM_TEXBIN")