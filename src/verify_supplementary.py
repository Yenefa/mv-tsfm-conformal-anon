"""Gate for the Supplementary Information file.

The SI is NOT covered by build_and_audit_paper.py (which only audits main.tex and
tables_generated.tex), so this script checks it explicitly:
  * it compiles with zero errors and zero undefined references/citations
  * it contains exactly the intended assets (2 figures + the supplementary table)
  * it does not duplicate main-text-only labels or reference labels it does not define
  * its page count stays in the expected band
"""
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "paper"
SI_TEX = PAPER / "supplementary.tex"
SI_LOG = PAPER / "supplementary.log"
SI_PDF = PAPER / "supplementary.pdf"

EXPECTED_FIGURES = {"figures/fig1_theory_barriers.pdf", "figures/fig5_case_trace.pdf"}
MAIN_ONLY_LABELS = {
    "sec:primary", "sec:cross_backbone", "sec:ablations", "sec:theory", "sec:intro",
    "fig:scale", "fig:cross_bb", "fig:window", "fig:theory", "fig:trace",
    "tab:primary_smd", "tab:cross_backbone", "tab:sweeps",
    "prop:marginal", "prop:ceiling", "prop:wrex", "rem:idep", "rem:selfblind",
    "eq:psat", "eq:spread", "eq:active", "eq:wrex", "eq:lrex", "eq:aci", "eq:aci_bound",
}
MAX_PAGES = 4


def main() -> int:
    errors: list[str] = []
    tex = SI_TEX.read_text(encoding="utf-8")

    figs = set(re.findall(r"\\includegraphics\[[^\]]*\]\{([^}]+)\}", tex))
    if figs != EXPECTED_FIGURES:
        errors.append(f"SI figures {sorted(figs)} != expected {sorted(EXPECTED_FIGURES)}")

    if tex.count("\\input{tables_supplementary.tex}") != 1:
        errors.append("SI must input tables_supplementary.tex exactly once")

    labels = set(re.findall(r"\\label\{([^}]+)\}", tex))
    leaked = labels & MAIN_ONLY_LABELS
    if leaked:
        errors.append(f"SI defines main-text-only labels: {sorted(leaked)}")

    refs = set(re.findall(r"\\(?:eq)?ref\{([^}]+)\}", tex))
    dangling = refs - labels
    if dangling:
        errors.append(f"SI references labels it does not define: {sorted(dangling)}")

    if re.search(r"\\begin\{itemize\}|\\begin\{enumerate\}", tex):
        errors.append("SI contains list environments (main-text bullet lists leaked in)")

    if not SI_LOG.exists() or not SI_PDF.exists():
        errors.append("SI has not been compiled")
    else:
        log = SI_LOG.read_text(encoding="utf-8", errors="replace")
        if re.search(r"^!", log, re.M):
            errors.append("SI compile log contains errors")
        if "undefined" in log.lower():
            errors.append("SI compile log reports undefined references/citations")
        m = re.findall(r"Output written on .*?\((\d+) pages", log)
        if not m:
            errors.append("could not read SI page count from log")
        elif int(m[-1]) > MAX_PAGES:
            errors.append(f"SI is {m[-1]} pages (expected <= {MAX_PAGES})")

    if errors:
        print("SUPPLEMENTARY GATE FAILED:")
        for e in errors:
            print("  -", e)
        return 1
    print("SUPPLEMENTARY GATE PASSED: 2 figures + 1 table, no leaked main-text labels, no dangling refs, page budget OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())