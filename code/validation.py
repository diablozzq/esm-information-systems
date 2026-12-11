"""Table 9: agreement of the final classification (data/qwen_tags.csv) with the blind full-text reference coding
(data/claude_tags.csv), plus the validation numbers the paper reports beside it.

References: a fresh Claude Sonnet instance per paper coded all 384 papers blind from the full text with the
classifier's tag definitions (sonnet_tags); Claude Opus coded 58 of them the same way (opus_tags). Where the pipeline
and Sonnet disagreed, a fresh Sonnet instance chose between the two answers, unlabelled and in random order
(sonnet_rechecked_tags). Only disagreements were re-checked, so the re-check can move the reference only toward the
pipeline: Table 9 gives each value from the as-coded reference to the re-checked one.

  study type, ESM claim : all papers
  IS topic              : study or software papers, pooled over the topic tags (kappa: median over tags)
  recall, sampling      : papers both sides call ESM studies; one-vs-rest per category, pooled

    python validation.py     # writes results/table9_validation.csv, validation_full.csv, validation.json
"""

import json

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

import common as C


def as_reference(tags: set) -> dict:
    return {"study": "study" in tags, "claims_esm": "claims-esm" in tags,
            "esm_study": "study" in tags and "claims-esm" in tags, "recall": C.first(tags, C.RECALL),
            "sampling": C.first(tags, C.SAMPLING), "topics": {t for t in C.TOPIC_TAGS if t in tags}}


def as_pipeline(q: pd.DataFrame) -> dict:
    return {k: {"study": r.study, "claims_esm": r.claims_esm, "esm_study": r.esm_study, "applied": r.applied,
                "recall": r.recall if r.esm_study else None, "sampling": r.sampling if r.esm_study else None,
                "topics": C.split(r.topics)} for k, r in q.iterrows()}


def counts(pred, truth):
    p, t = np.array(pred, bool), np.array(truth, bool)
    return int((p & t).sum()), int((~p & t).sum()), int((~p & ~t).sum()), int((p & ~t).sum())


def score(model: dict, ref: dict) -> pd.DataFrame:
    keys = [k for k in ref if k in model]
    applied = [k for k in keys if model[k]["applied"]]
    both = [k for k in keys if model[k]["esm_study"] and ref[k]["esm_study"]]
    rows = []
    for family in ("study", "claims_esm"):
        m, r = [model[k][family] for k in keys], [ref[k][family] for k in keys]
        rows.append((family, len(keys), *counts(m, r), np.mean([a == b for a, b in zip(m, r)]), cohen_kappa_score(m, r)))
    per_tag = [([t in model[k]["topics"] for k in applied], [t in ref[k]["topics"] for k in applied]) for t in C.TOPIC_TAGS]
    tp, fn, tn, fp = map(sum, zip(*(counts(m, r) for m, r in per_tag)))
    kappa = [cohen_kappa_score(m, r) for m, r in per_tag if any(m) or any(r)]
    rows.append(("IS topic", len(applied), tp, fn, tn, fp, (tp + tn) / (tp + fn + tn + fp), float(np.nanmedian(kappa))))
    for family, cats in (("recall", list(C.RECALL)), ("sampling", list(C.SAMPLING))):
        cats = cats + [C.UNCLASSIFIED]
        m, r = [model[k][family] for k in both], [ref[k][family] for k in both]
        tp, fn, tn, fp = map(sum, zip(*(counts([x == c for x in m], [x == c for x in r]) for c in cats if c in r or c in m)))
        rows.append((family, len(both), tp, fn, tn, fp, np.mean([a == b for a, b in zip(m, r)]), cohen_kappa_score(m, r)))
    out = pd.DataFrame(rows, columns=["classification", "papers", "tp", "fn", "tn", "fp", "agreement", "kappa"])
    for col, (a, b) in {"sens": ("tp", "fn"), "spec": ("tn", "fp")}.items():
        out[col], out[col + "_lo"], out[col + "_hi"] = zip(*(C.wilson(x[a], x[a] + x[b]) for _, x in out.iterrows()))
    return out


def reference_agreement(sonnet: dict, opus: dict) -> dict:
    """Sonnet against Opus on the papers Opus coded, every tag."""
    keys = [k for k in opus if k in sonnet]
    tags = sorted(set().union(*(sonnet[k] | opus[k] for k in keys)))
    agree, kappa = [], []
    for t in tags:
        a, b = [t in sonnet[k] for k in keys], [t in opus[k] for k in keys]
        agree.append(np.mean([x == y for x, y in zip(a, b)]))
        if len(set(a) | set(b)) > 1:
            kappa.append(cohen_kappa_score(a, b))
    return {"papers": len(keys), "tags": len(tags), "agreement": float(np.mean(agree)), "median_kappa": float(np.median(kappa))}


def open_decisions(q: pd.DataFrame) -> dict:
    """Decisions the pipeline left open, and how Claude's full-text classification closed them."""
    fills = C.claude_fills()
    by_field = {"literature_type": q.index[q.literature_type.eq("")], "topics": q.index[q.topics.eq("")],
                "recall": q.index[q.recall.eq(C.UNCLASSIFIED)], "sampling": q.index[q.sampling.eq(C.UNCLASSIFIED)]}
    opened = {(k, f) for f, ks in by_field.items() for k in ks}
    assert opened == set(fills), "open_decision_fills does not cover exactly the pipeline's open decisions"
    return {"open": len(opened), "by_field": {f: len(ks) for f, ks in by_field.items()},
            "classified_by_claude": sum(v != C.NOT_SPECIFIED for v in fills.values()),
            "not_reported": sum(v == C.NOT_SPECIFIED for v in fills.values())}


def table9(full: pd.DataFrame) -> pd.DataFrame:
    """Each value as a range from the as-coded reference to the re-checked one."""
    names = {"study": "Study type", "claims_esm": "ESM claim", "IS topic": "IS and computing topic",
             "recall": "Recall window", "sampling": "Sampling method"}
    a = full[full.reference == "Sonnet"].set_index("classification")
    b = full[full.reference == "Sonnet re-checked"].set_index("classification")
    span = lambda x, y, fmt: fmt(x) if fmt(x) == fmt(y) else f"{fmt(min(x, y))}–{fmt(max(x, y))}"
    two = lambda v: f"{v:.2f}"
    return pd.DataFrame([{"Classification": names[c],
                          "Papers scored": span(a.at[c, "papers"], b.at[c, "papers"], str),
                          "Sensitivity": span(a.at[c, "sens"], b.at[c, "sens"], two),
                          "Specificity": span(a.at[c, "spec"], b.at[c, "spec"], two),
                          "Cohen's kappa": span(a.at[c, "kappa"], b.at[c, "kappa"], two)} for c in names])


def main():
    C.RESULTS.mkdir(exist_ok=True)
    q = C.qwen()
    model = as_pipeline(q)
    sonnet, rechecked, opus = C.claude("sonnet_tags"), C.claude("sonnet_rechecked_tags"), C.claude("opus_tags")
    refs = {"Sonnet": sonnet, "Sonnet re-checked": rechecked, "Opus (58)": opus}
    full = pd.concat([score(model, {k: as_reference(v) for k, v in ref.items()}).assign(reference=name)
                      for name, ref in refs.items()])
    full.to_csv(C.RESULTS / "validation_full.csv", index=False)
    t9 = table9(full)
    t9.to_csv(C.RESULTS / "table9_validation.csv", index=False)
    facts = {"reference_agreement_sonnet_opus": reference_agreement(sonnet, opus), "open_decisions": open_decisions(q)}
    (C.RESULTS / "validation.json").write_text(json.dumps(facts, indent=2), encoding="utf-8")
    pd.set_option("display.width", 200)
    print(t9.to_string(index=False))
    print(json.dumps(facts, indent=2))


if __name__ == "__main__":
    main()
