"""Compile Springer Nature LaTeX manuscript with TeX Live 2026 and run strict QA/audit gates."""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.paths import PAPER_ROOT as PAPER, ROOT, TEXBIN


def run_step(cmd: list[str], cwd: Path, env: dict[str, str]) -> tuple[int, str]:
    p = subprocess.run(cmd, cwd=str(cwd), env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
    return p.returncode, (p.stdout or "") + "\n" + (p.stderr or "")


def audit_tex(tex_path: Path, bib_path: Path) -> list[str]:
    errors: list[str] = []
    tex = tex_path.read_text(encoding="utf-8")
    bib = bib_path.read_text(encoding="utf-8")

    # Also inspect included tables_generated.tex
    full_tex = tex
    tab_p = PAPER / "tables_generated.tex"
    if tab_p.exists():
        full_tex += "\n" + tab_p.read_text(encoding="utf-8")

    # Gate 1: No leftover placeholders or internal local paths
    import getpass
    forbidden = ("TODO", "TBD", "FIXME", "C:\\dev", "C:/dev", "AppData", getpass.getuser())
    for bad in forbidden:
        if bad in full_tex:
            errors.append(f"Forbidden token found in manuscript: {bad!r}")

    # Gate 2: Every citation key exists in references.bib
    bib_keys = set(re.findall(r"@\w+\{([^,\s]+)\s*,", bib))
    cited_keys: set[str] = set()
    for grp in re.findall(r"\\cite[a-zA-Z]*\{([^}]+)\}", full_tex):
        for k in grp.split(","):
            k = k.strip()
            if k:
                cited_keys.add(k)
    missing_bib = sorted(cited_keys - bib_keys)
    if missing_bib:
        errors.append(f"Cited keys missing from references.bib: {missing_bib}")

    # Gate 3: Every referenced figure file exists
    for fig in re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", full_tex):
        fp = PAPER / fig
        if not fp.exists():
            errors.append(f"Missing figure file: {fp}")

    # Gate 4: Every \ref{...} matches a \label{...}
    labels = set(re.findall(r"\\label\{([^}]+)\}", full_tex))
    refs = set(re.findall(r"\\ref\{([^}]+)\}", full_tex))
    missing_refs = sorted(refs - labels)
    if missing_refs:
        errors.append(f"Undefined \\ref labels: {missing_refs}")

    return errors


def main() -> int:
    tex_path = PAPER / "main.tex"
    bib_path = PAPER / "references.bib"
    if not tex_path.exists():
        print(f"ERROR: {tex_path} not found")
        return 1

    errs = audit_tex(tex_path, bib_path)
    if errs:
        print("PRE-BUILD AUDIT FAILED:")
        for e in errs:
            print("  -", e)
        return 1

    env = dict(os.environ)
    env["PATH"] = str(TEXBIN) + ";" + env.get("PATH", "")

    pdflatex = str(TEXBIN / "pdflatex.exe")
    bibtex = str(TEXBIN / "bibtex.exe")
    steps = [
        [pdflatex, "-interaction=nonstopmode", "main.tex"],
        [bibtex, "main"],
        [pdflatex, "-interaction=nonstopmode", "main.tex"],
        [pdflatex, "-interaction=nonstopmode", "main.tex"],
        [pdflatex, "-interaction=nonstopmode", "main.tex"],
    ]
    last_log = ""
    for i, cmd in enumerate(steps, 1):
        rc, out = run_step(cmd, PAPER, env)
        last_log = out
        print(f"[{i}/{len(steps)}] {' '.join(cmd)} -> rc={rc}")
        if rc != 0 and cmd[0] == bibtex:
            print(out[-2000:])
            return 1

    log_file = PAPER / "main.log"
    log_text = log_file.read_text(encoding="utf-8", errors="replace") if log_file.exists() else last_log
    bbl_file = PAPER / "main.bbl"
    bbl_text = bbl_file.read_text(encoding="utf-8", errors="replace") if bbl_file.exists() else ""
    undef_cites = re.findall(r"LaTeX Warning: Citation .* undefined", log_text)
    undef_refs = re.findall(r"LaTeX Warning: Reference .* undefined", log_text)
    rerun_warns = re.findall(r"LaTeX Warning: Label\(s\) may have changed.*", log_text)
    bbl_qmarks = "???" in bbl_text
    pdf_path = PAPER / "main.pdf"

    report = {
        "pdf_exists": pdf_path.exists(),
        "pdf_bytes": pdf_path.stat().st_size if pdf_path.exists() else 0,
        "undefined_citations": undef_cites,
        "undefined_references": undef_refs,
        "rerun_warnings": rerun_warns,
        "bbl_has_qmarks": bbl_qmarks,
        "pre_build_errors": errs,
    }
    (ROOT / "results" / "paper_build_audit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    if not pdf_path.exists() or pdf_path.stat().st_size < 10000 or undef_cites or undef_refs or rerun_warns or bbl_qmarks:
        print("BUILD AUDIT FAILED!")
        print(log_text[-2500:])
        return 1
    print("--- supplementary gate ---")
    si_rc = subprocess.call([sys.executable, str(ROOT / "src" / "verify_supplementary.py")])
    if si_rc != 0:
        print("BUILD AUDIT FAILED (supplementary gate)!")
        return 1
    print("BUILD + AUDIT PASSED CLEANLY!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
