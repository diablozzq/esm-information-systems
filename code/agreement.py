"""Agreement between two independent models: Qwen 3.8 (vote_tags in data/qwen_tags.csv) and GPT-OSS-20B (the
submitted version's run, data/gpt_oss_tags.csv), each tag counted at two or more of three votes.

GPT-OSS ran an earlier prompt set over the publisher-search papers only, so the two are compared on the papers both
classified and the tags whose name and definition carried over. Agreement between models measures reliability, not
accuracy: two models can share an error.

    python agreement.py     # writes results/model_agreement.csv and results/model_agreement.json
"""

import json

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

import common as C

SHARED = ["study", "literature_review", "method", "within-person", "in-situ", "event-contingent", *C.TOPICS]


def tag_matrix(tags: pd.Series) -> pd.DataFrame:
    sets = tags.map(lambda v: {t.casefold() for t in C.split(v)})
    return pd.DataFrame({t: sets.map(lambda s: t in s) for t in SHARED}, index=tags.index)


def main():
    C.RESULTS.mkdir(exist_ok=True)
    qwen, gpt = tag_matrix(C.read("qwen")["vote_tags"]), tag_matrix(C.read("gpt_oss")["tags"])
    keys = qwen.index.intersection(gpt.index)
    rows = []
    for tag in SHARED:
        x, y = qwen.loc[keys, tag].to_numpy(int), gpt.loc[keys, tag].to_numpy(int)
        hits = int((x == y).sum())
        _, lo, hi = C.wilson(hits, len(keys))
        rows.append({"tag": tag, "papers": len(keys), "qwen": int(x.sum()), "gpt_oss": int(y.sum()),
                     "agreement": hits / len(keys), "agreement_lo": lo, "agreement_hi": hi,
                     "kappa": cohen_kappa_score(x, y) if len(set(x) | set(y)) > 1 else np.nan})
    table = pd.DataFrame(rows)
    table.to_csv(C.RESULTS / "model_agreement.csv", index=False)
    facts = {"papers": len(keys), "tags": len(table), "mean_agreement": float(table.agreement.mean()),
             "median_kappa": float(table.kappa.median())}
    (C.RESULTS / "model_agreement.json").write_text(json.dumps(facts, indent=2), encoding="utf-8")
    print(table.round(2).to_string(index=False))
    print(json.dumps(facts, indent=2))


if __name__ == "__main__":
    main()
