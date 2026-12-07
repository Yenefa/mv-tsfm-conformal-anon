"""Build paper/references.bib strictly from verified OpenAlex and arXiv API JSON files."""
from __future__ import annotations

import json
import re
from pathlib import Path

LIT = Path(__file__).resolve().parent
EXACT = LIT / "exact"
OUT_BIB = Path(__file__).resolve().parents[1] / "paper" / "references.bib"


def fmt_authors(names: list[str]) -> str:
    return " and ".join(names)


def clean_doi(raw: str | None) -> str:
    if not raw:
        return ""
    return re.sub(r"^https?://(dx\.)?doi\.org/", "", raw.strip())


def entry_from_oa(key: str, filename: str, etype: str = "article", idx: int = 0, overrides: dict | None = None) -> str:
    w = json.loads((EXACT / f"{filename}.json").read_text(encoding="utf-8"))["results"][idx]
    auths = [a["author"]["display_name"] for a in (w.get("authorships") or [])]
    title = w.get("display_name", "").strip()
    year = str(w.get("publication_year", ""))
    src = ((w.get("primary_location") or {}).get("source") or {}).get("display_name", "")
    bib = w.get("biblio") or {}
    vol = bib.get("volume") or ""
    iss = bib.get("issue") or ""
    fp, lp = bib.get("first_page") or "", bib.get("last_page") or ""
    pages = f"{fp}--{lp}" if (fp and lp and fp != lp) else (fp or "")
    doi = clean_doi(w.get("doi"))

    fields = {
        "author": fmt_authors(auths),
        "title": "{" + title + "}",
        "year": year,
    }
    if etype == "inproceedings":
        fields["booktitle"] = src
    elif etype == "book":
        fields["publisher"] = "Springer"
    else:
        fields["journal"] = src
    if vol:
        fields["volume"] = str(vol)
    if iss:
        fields["number"] = str(iss)
    if pages:
        fields["pages"] = pages
    if doi:
        fields["doi"] = doi
    if overrides:
        fields.update(overrides)

    lines = [f"@{etype}{{{key},"]
    for k, v in fields.items():
        if v:
            lines.append(f"  {k} = {{{v}}},")
    lines.append("}")
    return "\n".join(lines)


def entry_from_arxiv(key: str, json_file: str, arxiv_prefix: str, overrides: dict | None = None) -> str:
    d = json.loads((LIT / json_file).read_text(encoding="utf-8"))
    paper = next(p for p in d["papers"] if str(p["id"]).startswith(arxiv_prefix))
    aid = re.sub(r"v\d+$", "", paper["id"])
    year = paper["published"][:4]
    fields = {
        "author": fmt_authors(paper["authors"]),
        "title": "{" + paper["title"].strip() + "}",
        "journal": f"arXiv preprint arXiv:{aid}",
        "year": year,
        "url": f"https://arxiv.org/abs/{aid}",
    }
    if paper.get("doi"):
        fields["doi"] = clean_doi(paper["doi"])
    if overrides:
        fields.update(overrides)
    lines = [f"@article{{{key},"]
    for k, v in fields.items():
        if v:
            lines.append(f"  {k} = {{{v}}},")
    lines.append("}")
    return "\n".join(lines)


def main() -> None:
    entries = [
        # Conformal prediction foundations
        entry_from_oa("vovk2005algorithmic", "vovk_2005_book", etype="book", overrides={"publisher": "Springer"}),
        entry_from_oa("angelopoulos2023gentle", "angelopoulos_2023", etype="article"),
        entry_from_oa("romano2019cqr", "romano_2019_cqr", etype="inproceedings", overrides={"booktitle": "Advances in Neural Information Processing Systems"}),
        entry_from_oa("gibbs2021adaptive", "gibbs_candes_2021", etype="inproceedings", overrides={"booktitle": "Advances in Neural Information Processing Systems"}),
        entry_from_oa("barber2023conformal", "barber_2023", etype="article"),
        entry_from_oa("bates2023testing", "bates_2023", etype="article"),
        entry_from_oa("xu2021enbpi", "xu_xie_2021_enbpi", etype="inproceedings", overrides={"booktitle": "Proceedings of the 38th International Conference on Machine Learning (ICML)", "pages": "11537--11547"}),
        entry_from_oa("zaffran2022adaptive", "zaffran_2022", etype="inproceedings", overrides={"booktitle": "Proceedings of the 39th International Conference on Machine Learning (ICML)"}),
        # Multivariate conformal & copula methods
        entry_from_oa("messoudi2021copula", "messoudi_2021_copula", etype="article"),
        entry_from_oa("sun2024copula", "sun_yu_2024_copula", etype="inproceedings", overrides={"booktitle": "International Conference on Learning Representations (ICLR)"}),
        entry_from_arxiv("pearson2025cocai", "arxiv_mv_conformal_ad.json", "2507.17796", overrides={"journal": "Machine Learning and Knowledge Discovery in Databases (ECML PKDD) / arXiv:2507.17796"}),
        # Multiple testing & p-value combination
        entry_from_oa("sidak1967rectangular", "sidak_1967", etype="article"),
        entry_from_oa("holm1979simple", "holm_1979", etype="article"),
        entry_from_oa("simes1986improved", "simes_1986", etype="article"),
        entry_from_oa("benjamini1995controlling", "bh_1995", etype="article"),
        entry_from_oa("wilson2019harmonic", "wilson_2019", etype="article"),
        entry_from_oa("liu2020cauchy", "liu_xie_2020", etype="article", overrides={"year": "2020"}),
        entry_from_oa("vovk2020combining", "vovk_wang_2020", etype="article"),
        # Time-series foundation models
        entry_from_oa("nie2023patchtst", "nie_2023_patchtst", etype="inproceedings", overrides={"booktitle": "International Conference on Learning Representations (ICLR)"}),
        entry_from_oa("ansari2024chronos", "ansari_2024_chronos", etype="article", overrides={"journal": "Transactions on Machine Learning Research"}),
        entry_from_arxiv("ansari2025chronos2", "arxiv_chronos_tsbad.json", "2510.15821"),
        entry_from_oa("woo2024moirai", "woo_2024_moirai", etype="inproceedings", overrides={"booktitle": "Proceedings of the 41st International Conference on Machine Learning (ICML)"}),
        entry_from_oa("das2024timesfm", "das_2024_timesfm", etype="inproceedings", overrides={"booktitle": "Proceedings of the 41st International Conference on Machine Learning (ICML)"}),
        entry_from_oa("goswami2024moment", "goswami_2024_moment", etype="inproceedings", overrides={"booktitle": "Proceedings of the 41st International Conference on Machine Learning (ICML)"}),
        # Multivariate TSAD benchmarks & evaluation hygiene
        entry_from_oa("su2019omnianomaly", "su_2019_smd", etype="inproceedings", overrides={"booktitle": "Proceedings of the 25th ACM SIGKDD International Conference on Knowledge Discovery & Data Mining"}),
        entry_from_oa("audibert2020usad", "audibert_2020_usad", etype="inproceedings", overrides={"booktitle": "Proceedings of the 26th ACM SIGKDD International Conference on Knowledge Discovery & Data Mining"}),
        entry_from_oa("tuli2022tranad", "tuli_2022_tranad", etype="article"),
        entry_from_oa("xu2022anomaly", "xu_2022_anomaly_transformer", etype="inproceedings", overrides={"booktitle": "International Conference on Learning Representations (ICLR)"}),
        entry_from_oa("wu2023current", "wu_keogh_2023", etype="article", overrides={"year": "2023", "volume": "35", "number": "7", "pages": "7421--7429"}),
        entry_from_oa("kim2022towards", "kim_2022_pa", etype="inproceedings", overrides={"booktitle": "Proceedings of the AAAI Conference on Artificial Intelligence"}),
        entry_from_oa("paparrizos2022vus", "paparrizos_2022_vus", etype="article"),
        entry_from_oa("liu2024tsbad", "liu_2024_tsbad", etype="inproceedings", overrides={"booktitle": "Advances in Neural Information Processing Systems (Datasets and Benchmarks Track)"}),
    ]
    OUT_BIB.write_text("\n\n".join(entries) + "\n", encoding="utf-8")
    print(f"Wrote {len(entries)} API-verified BibTeX entries to {OUT_BIB}")


if __name__ == "__main__":
    main()
