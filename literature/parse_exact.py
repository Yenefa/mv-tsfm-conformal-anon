import json
import pathlib

root = pathlib.Path(__file__).resolve().parent / "exact"
out_lines = []
for p in sorted(root.glob("*.json")):
    d = json.loads(p.read_text(encoding="utf-8"))
    out_lines.append(f"--- {p.name} ---")
    for w in d.get("results", [])[:2]:
        src = ((w.get("primary_location") or {}).get("source") or {}).get("display_name", "")
        auths = ", ".join(a["author"]["display_name"] for a in (w.get("authorships") or [])[:4])
        bib = w.get("biblio") or {}
        pages = f"{bib.get('first_page')}-{bib.get('last_page')}" if bib.get("first_page") else ""
        line = (
            f"  {w.get('publication_year')} | cites={w.get('cited_by_count')} | "
            f"{w.get('display_name')} | {auths} | {src} | vol={bib.get('volume')} "
            f"iss={bib.get('issue')} pp={pages} | {w.get('doi')} | {w.get('id')}"
        )
        out_lines.append(line)

text = "\n".join(out_lines)
(root.parent / "exact_summary.txt").write_text(text, encoding="utf-8")
print(text)
