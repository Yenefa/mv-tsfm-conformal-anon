import json
import pathlib
import sys

lit = pathlib.Path(__file__).resolve().parent
for path in sorted(lit.glob("*.json")):
    try:
        d = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        print(f"=== {path.name}: ERROR {exc} ===")
        continue
    if "papers" in d:
        print(f"=== {path.name} (arXiv, n={len(d['papers'])}) ===")
        for p in d["papers"]:
            auths = ", ".join(p.get("authors", [])[:3])
            print(f"  [{p.get('id')}] ({str(p.get('published',''))[:4]}) {p.get('title')} | {auths} | doi={p.get('doi')}")
    elif "results" in d:
        print(f"=== {path.name} (OpenAlex, n={len(d['results'])}) ===")
        for w in d["results"]:
            src = ((w.get("primary_location") or {}).get("source") or {}).get("display_name", "")
            auths = ", ".join(a["author"]["display_name"] for a in (w.get("authorships") or [])[:3])
            print(f"  [{w.get('publication_year')}] (cites={w.get('cited_by_count')}) {w.get('display_name')} | {auths} | {src} | {w.get('doi')} | {w.get('id')}")
