"""The label each paper is counted under in Figures 7-10, as a readable spreadsheet.

data/qwen_tags.csv holds the pipeline's own decisions:
  literature type, ESM claim, sampling : two quote-checked coders + a full-text tiebreak
  recall                               : one call listing each repeated item with its window, shortest kept
  IS topic                             : at least two of three production votes
Decisions the pipeline left open (empty, or "unclassified") take Claude's full-text classification
(open_decision_fills in data/claude_tags.csv); one the paper does not report is Not Specified.

    python labels.py     # writes results/esm_is_classifications.xlsx and .csv
"""

import pandas as pd

import common as C


def with_fills(q: pd.DataFrame) -> pd.DataFrame:
    fills = C.claude_fills()
    out = q.copy()
    out["filled_by_claude"] = ""
    for k, r in q.iterrows():
        filled = []
        for field in ("literature_type", "topics"):
            if not r[field] and fills.get((k, field)) not in (None, "", C.NOT_SPECIFIED):
                out.at[k, field] = fills[(k, field)]
                filled.append(field)
        if r["esm_study"]:
            for field in ("recall", "sampling"):
                if r[field] == C.UNCLASSIFIED:
                    out.at[k, field] = fills.get((k, field)) or C.NOT_SPECIFIED
                    if out.at[k, field] != C.NOT_SPECIFIED:
                        filled.append(field)
        out.at[k, "filled_by_claude"] = ";".join(filled)
    return out


def main():
    C.RESULTS.mkdir(exist_ok=True)
    q = C.qwen()
    final = with_fills(q)
    names = {**C.LITERATURE, **C.TOPICS, **C.RECALL, **C.SAMPLING, C.NOT_SPECIFIED: "Not Specified"}
    readable = lambda v: "; ".join(names.get(t, t) for t in C.split(v))
    sheet = pd.DataFrame({
        "Key": final.index, "DOI": final["doi"], "Title": final["title"], "Authors": final["authors"],
        "Publication": final["publication"],
        "Journal type": [C.journal_type(p, c) for p, c in zip(final["publication"], final["scimago_categories"])],
        "Literature type": final["literature_type"].map(readable), "ESM study": final["esm_study"],
        "IS topics": final["topics"].map(readable), "Maximum recall": final["recall"].map(readable),
        "Sampling method": final["sampling"].map(readable), "Filled by Claude": final["filled_by_claude"],
    }).reset_index(drop=True)
    sheet.to_csv(C.RESULTS / "esm_is_classifications.csv", index=False)
    sheet.to_excel(C.RESULTS / "esm_is_classifications.xlsx", sheet_name="Classifications", index=False)
    esm = q[q.esm_study]
    print(f"papers {len(q)}, studies {q.study.sum()}, ESM claims {q.claims_esm.sum()}, ESM studies {len(esm)}")


if __name__ == "__main__":
    main()
