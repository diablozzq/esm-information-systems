"""Figure 5: the PRISMA 2020 flow, from data/search_records.csv.

The records come in three lists:
  publisher         the publishers' full-text searches
  scopus_search     the Scopus title/abstract search
  scopus_retrieval  the Scopus records taken forward for full-text retrieval
Only records in the journal frame (in_frame) are identified. Records found by both searches, and duplicate DOIs, are
removed before screening; then papers with no full text, non-journal items and 2026 papers (a partial year).

    python prisma.py     # writes results/figures/fig05_prisma.png and results/prisma_counts.json
"""

import json
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Rectangle  # noqa: E402

import common as C  # noqa: E402

DATABASES = {"ACM": "ACM Digital Library", "IEEE": "IEEE Xplore", "Elsevier": "Elsevier (ScienceDirect)",
             "Sage": "Sage", "TayloraAndFrancis": "Taylor & Francis", "Wiley": "Wiley", "Informs": "INFORMS",
             "AISLibrary": "AIS eLibrary"}
NON_JOURNAL = {"conferencePaper": ("conference paper", "conference papers"), "book": ("book", "books"),
               "preprint": ("preprint", "preprints")}
LAST_YEAR = 2025
FONT = {"font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"]}


def norm(title) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(title).lower()).strip()


def counts() -> dict:
    records = pd.read_csv(C.DATA / "search_records.csv", dtype=str, keep_default_na=False)
    records = records[records["in_frame"].eq("True")]
    publisher = records[records["list"].eq("publisher")].copy()
    doi = publisher["doi"].str.casefold()
    publisher["dup"] = doi.ne("") & doi.duplicated(keep="first")

    scopus = records[records["list"].eq("scopus_search") & records["term_in_title_abstract"].eq("True")
                     & (pd.to_numeric(records["year"], errors="coerce") <= LAST_YEAR)]
    both = scopus["doi"].str.casefold().isin(set(doi) - {""}) | scopus["title"].map(norm).isin(set(publisher["title"].map(norm)))
    scopus_only = scopus[~both]
    retrieval = records[records["list"].eq("scopus_retrieval")]
    not_taken = int((~(scopus_only["doi"].str.casefold().isin(set(retrieval["doi"].str.casefold()) - {""})
                       | scopus_only["title"].map(norm).isin(set(retrieval["title"].map(norm))))).sum())

    screened = pd.concat([publisher[~publisher["dup"]], retrieval])
    no_text = screened["full_text_retrieved"].ne("True")
    late = pd.to_numeric(screened[~no_text]["year"], errors="coerce").eq(2026)
    in_window = screened[~no_text][~late]
    journal = in_window["item_type"].eq("journalArticle")
    included = in_window[journal]
    assert set(included["key"]) == set(C.read("qwen").index), "the included records are not the classified papers"
    years = pd.to_numeric(included["year"], errors="coerce").dropna()
    return {"publisher": len(publisher), "by_db": publisher["database"].value_counts().to_dict(), "scopus": len(scopus),
            "identified": len(publisher) + len(scopus), "both": int(both.sum()), "dup": int(publisher["dup"].sum()),
            "screened": len(screened) + not_taken, "no_pdf": int(no_text.sum()) + not_taken, "late": int(late.sum()),
            "included": len(included), "non_journal": in_window["item_type"][~journal].value_counts().to_dict(),
            "years": [int(years.min()), int(years.max())]}


def draw(c: dict, out):
    nl, indent = "\n", "      "
    with plt.rc_context(FONT):
        fig, ax = plt.subplots(figsize=(8.2, 10.6), dpi=200)
        ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")

        def box(x, y, w, h, text):
            ax.add_patch(Rectangle((x, y), w, h, linewidth=1.1, edgecolor="#000000", facecolor="#ffffff"))
            ax.text(x + 0.018, y + h - 0.018, text, ha="left", va="top", fontsize=9.5, linespacing=1.25)

        def stage(y, h, label):
            ax.add_patch(FancyBboxPatch((0.012, y), 0.05, h, boxstyle="round,pad=0,rounding_size=0.012",
                                        linewidth=1.4, edgecolor="#1F2A44", facecolor="#9DC3E6"))
            ax.text(0.037, y + h / 2, label, rotation=90, ha="center", va="center", fontsize=10, weight="bold")

        def arrow(x0, y0, x1, y1):
            ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                        arrowprops=dict(arrowstyle="-|>", lw=0.9, color="#000000", shrinkA=0, shrinkB=0))

        ax.add_patch(FancyBboxPatch((0.11, 0.958), 0.86, 0.034, boxstyle="round,pad=0,rounding_size=0.008",
                                    linewidth=1.1, edgecolor="#C09000", facecolor="#FFC000"))
        ax.text(0.54, 0.975, "Identification of studies via databases and registers", ha="center", va="center",
                fontsize=10.5, weight="bold")
        stage(0.56, 0.38, "Identification")
        stage(0.25, 0.27, "Screening")
        stage(0.03, 0.18, "Included")
        L, W, R, RW = 0.11, 0.43, 0.60, 0.37
        lines = ["Records identified from keywords", '("ecological momentary" OR', '"experience sampling" OR',
                 '"ambulatory assessment") in frame', "journals:", f"Publisher full-text searches (n = {c['publisher']}):"]
        lines += [f"{indent}{DATABASES[k]} (n = {n})" for k, n in
                  sorted(c["by_db"].items(), key=lambda kv: (-kv[1], list(DATABASES).index(kv[0])))]
        lines += [f"Scopus title/abstract search (n = {c['scopus']})"]
        box(L, 0.56, W, 0.38, nl.join(lines))
        box(R, 0.70, RW, 0.11, nl.join(["Records removed before screening:",
                                        f"{indent}Found by both searches (n = {c['both']})",
                                        f"{indent}Duplicate DOIs (n = {c['dup']})"]))
        arrow(L + W, 0.755, R, 0.755)
        arrow(L + W / 2, 0.56, L + W / 2, 0.52)
        box(L, 0.43, W, 0.09, f"Records screened (search term in{nl}full text or title/abstract){nl}(n = {c['screened']})")
        arrow(L + W / 2, 0.43, L + W / 2, 0.37)
        box(L, 0.29, W, 0.08, f"Reports sought for retrieval{nl}(n = {c['screened']})")
        nj = c["non_journal"]
        box(R, 0.255, RW, 0.17, nl.join([
            f"Reports not retrieved (n = {c['no_pdf'] + sum(nj.values())}):",
            f"{indent}No full text available (n = {c['no_pdf']})",
            f"{indent}Not a journal article (n = {sum(nj.values())}):",
            *[f"{indent}{indent}{v} {NON_JOURNAL.get(k, (k, k))[v != 1]}" for k, v in nj.items()]]))
        arrow(L + W, 0.33, R, 0.33)
        arrow(L + W / 2, 0.29, L + W / 2, 0.19)
        box(L, 0.05, W, 0.14, nl.join(["Studies included in LLM", "classification", f"(n = {c['included']})",
                                       f"Journal articles, {c['years'][0]}-{c['years'][1]}"]))
        box(R, 0.075, RW, 0.09, f"Reports excluded:{nl}{indent}Published in 2026, a partial{nl}{indent}year (n = {c['late']})")
        arrow(L + W, 0.12, R, 0.12)
        fig.savefig(out, bbox_inches="tight", facecolor="white")
        plt.close(fig)


def main():
    (C.RESULTS / "figures").mkdir(parents=True, exist_ok=True)
    c = counts()
    draw(c, C.RESULTS / "figures" / "fig05_prisma.png")
    (C.RESULTS / "prisma_counts.json").write_text(json.dumps(c, indent=2), encoding="utf-8")
    print(c)


if __name__ == "__main__":
    main()
