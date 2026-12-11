"""The classifier: reruns the model calls behind data/qwen_tags.csv from the papers' PDFs.

Needs the PDFs (not redistributed; name each <key>.pdf after data/qwen_tags.csv), an OpenAI-compatible server for
the model, and Node.js with `npm install` run in pipeline/quotes (the quote check). Every answer is appended to a
JSON-lines log in --out as it arrives, so an interrupted run resumes where it stopped.

    python classify.py votes --pdfs PDFS          # production run: three votes per prompt group (votes_responses.jsonl)
    python classify.py final --pdfs PDFS          # coders, tiebreak and recall (coder_a/b, tiebreak, recall.jsonl)
    python classify.py final --pdfs PDFS --keys 278XVTDA 29ZHXL3S   # a few papers
    python classify.py experiment --variant temp0 --keys ... --pdfs PDFS   # one Table 8 configuration

The text is PyMuPDF's page.get_text() over all pages, unmodified.
"""

import argparse
import json
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import httpx
import json_repair
import pandas as pd
import pymupdf

import prompts as P
from quotes import FOUND, QuoteChecker

ROOT = Path(__file__).resolve().parent.parent
MODEL = "Dragoy/Swift-1.5-Qwen3.8-27B-abliterated-NVFP4-NInfer"
VOTES, SEED, RETRY_STRIDE, PARSE_RETRIES = 3, 42, 1000, 3
MAX_TOKENS, MAX_PDF_CHARS = 16000, 400_000
QUOTE_RETRIES = 2
CODER_SEEDS = {"coder_a": 42, "coder_b": 43}
TIEBREAK_SEED = 11
TAG_GROUPS = ["literature_type", "esm_traits", "protocol", "topics"]
# Table 8's single-change configurations; the coder and tiebreak rows are the final pipeline itself.
EXPERIMENTS = {"temp0": {"temperature": 0.0}, "reasoning": {"reasoning_effort": "medium"}, "defs": {"revised": True},
               "defs_evidence": {"revised": True, "evidence": True}}
RECALL = ["immediate-recall", "hour-recall", "day-recall", "week-recall", "month-recall"]


class Classifier:
    def __init__(self, args):
        self.base_url, self.model, self.out = args.base_url.rstrip("/"), args.model, args.out
        self.pdfs = args.pdfs
        self.out.mkdir(parents=True, exist_ok=True)
        self.quotes = QuoteChecker(self.pdfs, self.out, args.node)
        self.lock = threading.Lock()
        self.papers = pd.read_csv(ROOT / "data" / "qwen_tags.csv", dtype=str).set_index("key")
        self.texts = {}

    # ---------- inputs and outputs ----------

    def text(self, key: str) -> str:
        if key not in self.texts:
            with pymupdf.open(self.pdfs / f"{key}.pdf") as doc:
                text = "".join(page.get_text() for page in doc)
            if len(text) > MAX_PDF_CHARS:
                raise ValueError(f"{key}: {len(text)} characters, over the {MAX_PDF_CHARS} limit")
            self.texts[key] = text
        return self.texts[key]

    def append(self, name: str, record: dict):
        with self.lock, (self.out / f"{name}.jsonl").open("a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    def done(self, name: str, unit) -> dict:
        path = self.out / f"{name}.jsonl"
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []
        return {unit(j): j for j in rows if j.get("tags") is not None or j.get("recall")}

    def run(self, name: str, jobs: list, work):
        with ThreadPoolExecutor(2) as pool:
            for record in pool.map(work, jobs):
                self.append(name, record)
        print(f"{name}: {len(jobs)} calls", flush=True)

    # ---------- model ----------

    def chat(self, messages, seed, max_tokens=MAX_TOKENS, temperature=1.0, reasoning_effort=None) -> dict:
        body = {"model": self.model, "messages": messages, "temperature": temperature, "top_p": 1.0,
                "max_tokens": max_tokens, "seed": seed}
        if reasoning_effort:
            body["reasoning_effort"] = reasoning_effort
        error = ""
        for attempt in range(3):
            started = time.time()
            try:
                r = httpx.post(f"{self.base_url}/chat/completions", json=body, timeout=1800)
                r.raise_for_status()
                answer = r.json()
                return {"content": answer["choices"][0]["message"].get("content") or "",
                        "finish_reason": answer["choices"][0].get("finish_reason"), "usage": answer.get("usage"),
                        "seconds": round(time.time() - started, 2), "attempts": attempt + 1}
            except Exception as e:
                error = f"{type(e).__name__}: {e}"
                time.sleep(5 * (attempt + 1))
        return {"content": "", "error": error}

    # ---------- production run: three votes ----------

    def vote(self, job) -> list:
        key, group, vote = job
        messages = [{"role": "system", "content": P.system_prompt(group)},
                    {"role": "user", "content": P.user_prompt(self.text(key))}]
        records = []
        # An answer with no parseable tag list is logged and asked again with a fresh seed.
        for retry in range(PARSE_RETRIES):
            seed = SEED + vote + RETRY_STRIDE * retry
            answer = self.chat(messages, seed)
            tags, unknown = parse_tags(answer["content"], group)
            records.append({"key": key, "group": group, "vote": vote, "retry": retry, "seed": seed, "tags": tags,
                            "unknown_tags": unknown, **answer, "at": datetime.now(timezone.utc).isoformat(timespec="seconds")})
            if tags is not None:
                break
        return records

    def votes(self, keys):
        done = {(j["key"], j["group"], j["vote"]) for j in self.done("votes_responses", lambda j: (j["key"], j["group"], j["vote"])).values()}
        jobs = [(k, g, v) for k in keys for g in P.GROUPS for v in range(VOTES) if (k, g, v) not in done]
        with ThreadPoolExecutor(2) as pool:
            for records in pool.map(self.vote, jobs):
                for r in records:
                    self.append("votes_responses", r)
        print(f"votes: {len(jobs)} calls", flush=True)

    # ---------- final pipeline ----------

    def coder(self, key, group, seed, revised=True, evidence=True) -> dict:
        """Tags with a supporting quote each; quotes not found in the PDF go back to the model (up to twice); a tag
        whose quote is still not found is dropped."""
        messages = [{"role": "system", "content": P.system_prompt(group, revised, evidence)},
                    {"role": "user", "content": P.user_prompt(self.text(key))}]
        history = []
        for attempt in range(QUOTE_RETRIES + 1):
            content = self.chat(messages, seed + RETRY_STRIDE * attempt)["content"]
            parsed, found_quotes = parse_evidence(content, group)
            if parsed is None:
                continue  # same messages, next seed
            tags, quotes = parsed, found_quotes
            checks = self.quotes.check([(t, key, quotes[t]) for t in tags if quotes.get(t)])
            status = {t: checks[t]["status"] if t in checks else "no-quote" for t in tags}
            history.append({"status": status, "evidence": quotes})
            missing = [t for t in tags if status[t] not in FOUND]
            if not missing or attempt == QUOTE_RETRIES:
                break
            messages = messages[:2] + [{"role": "assistant", "content": content},
                                       {"role": "user", "content": P.QUOTE_RETRY.format(missing="\n".join(
                                           f'- {t}: "{quotes.get(t, "(no quote given)")}"' for t in missing))}]
        if not history:
            return {"key": key, "group": group, "tags": None}
        kept = [t for t in tags if status[t] in FOUND]
        return {"key": key, "group": group, "seed": seed, "tags": kept, "proposed": tags, "evidence": quotes,
                "status": status, "first_status": history[0]["status"], "first_evidence": history[0]["evidence"],
                "first_tags": list(history[0]["status"]), "attempts": len(history),
                "pages": {t: checks[t].get("page") for t in kept if t in checks},
                "matched": {t: checks[t].get("text") for t in kept if t in checks}}

    def tiebreak(self, key, group, a, b) -> dict:
        """The full text and both coders' answers decide each disputed tag; a tag upheld on a quote that cannot be
        found in the PDF (after one retry) is not upheld."""
        tags_a, tags_b = {t.casefold() for t in a["tags"]}, {t.casefold() for t in b["tags"]}
        disputed, agreed = sorted(tags_a ^ tags_b), sorted(tags_a & tags_b)
        if not disputed:
            return {"key": key, "group": group, "tags": agreed, "tiebreaks": []}
        spec = P.GROUPS[group]
        shown = {n.casefold(): k for k, _, n in spec} | {k.casefold(): k for k, _, _ in spec}
        definition = {n.casefold(): P.REVISED.get(k, t) for k, t, n in spec} | {k.casefold(): P.REVISED.get(k, t) for k, t, _ in spec}
        canonical = {k.casefold(): n.casefold() for k, _, n in spec} | {n.casefold(): n.casefold() for _, _, n in spec}
        view = lambda j: json.dumps({"tags": j["tags"], "evidence": {t: j["evidence"].get(t, "") for t in j["tags"]}},
                                    ensure_ascii=False)
        messages = [{"role": "system", "content": P.TIEBREAK_SYSTEM.format(
                        definitions="\n".join(f"{shown[t]}: {definition[t]}" for t in disputed))},
                    {"role": "user", "content": P.TIEBREAK_USER.format(
                        article=self.text(key), a=view(a), b=view(b), tags=", ".join(shown[t] for t in disputed))}]
        decided, status = {}, {}
        for attempt in range(2):
            content = self.chat(messages, TIEBREAK_SEED + RETRY_STRIDE * attempt, max_tokens=4000)["content"]
            try:
                raw = json_repair.loads(strip_thinking(content)).get("decisions") or {}
            except Exception:
                raw = {}
            got = {canonical[k.casefold()]: v for k, v in raw.items()
                   if isinstance(k, str) and isinstance(v, dict) and canonical.get(k.casefold()) in disputed}
            decided.update(got)
            checks = self.quotes.check([(t, key, str(v.get("quote") or "")) for t, v in got.items() if v.get("quote")])
            status.update({t: checks[t]["status"] if t in checks else "no-quote" for t in got})
            missing = [t for t in disputed if t not in decided or (decided[t].get("applies") and status.get(t) not in FOUND)]
            if not missing or attempt:
                break
            messages += [{"role": "assistant", "content": content},
                         {"role": "user", "content": P.TIEBREAK_RETRY.format(missing="\n".join(
                             f'- {shown[t]}: "{decided.get(t, {}).get("quote", "(no decision)")}"' for t in missing))}]
        final, calls = list(agreed), []
        for t in disputed:
            d = decided.get(t, {})
            upheld = bool(d.get("applies")) and status.get(t) in FOUND
            calls.append({"tag": t, "applies": upheld, "said": bool(d.get("applies")), "quote_status": status.get(t),
                          "quote": d.get("quote"), "reason": d.get("reason"), "holder": "a" if t in tags_a else "b"})
            if upheld:
                final.append(t)
        return {"key": key, "group": group, "tags": sorted(final), "tiebreaks": calls}

    def recall(self, key, variant="final", seed=SEED) -> dict:
        """One category per quoted item, the shortest kept (or, for the single-choice variants, the model's answer)."""
        messages = [{"role": "system", "content": P.RECALL_PROMPTS[variant]},
                    {"role": "user", "content": P.user_prompt(self.text(key))}]
        for attempt in range(3):
            content = self.chat(messages, seed + RETRY_STRIDE * attempt)["content"]
            try:
                j = json_repair.loads(content.split("</think>")[-1])
                if variant in ("final", "reworded_items"):
                    cats = {str(i.get("category", "")).strip().lower() for i in j.get("items", []) if isinstance(i, dict)}
                    answer = next((r for r in RECALL if r in cats), "unclassified")
                else:
                    answer = str(j.get("recall", "")).strip().lower()
                if answer in RECALL + ["unclassified"]:
                    return {"key": key, "recall": answer, "items": j.get("items", [])}
            except Exception:
                pass
        return {"key": key, "recall": None}

    def experiment(self, keys, variant):
        """One Table 8 configuration, one call per paper (and prompt group), seed 42."""
        if variant.startswith("recall_"):
            done = self.done(variant, lambda j: j["key"])
            return self.run(variant, [k for k in keys if k not in done], lambda k: self.recall(k, variant[len("recall_"):]))
        options = EXPERIMENTS[variant]

        def ask(kg):
            key, group = kg
            messages = [{"role": "system", "content": P.system_prompt(group, options.get("revised", False),
                                                                      options.get("evidence", False))},
                        {"role": "user", "content": P.user_prompt(self.text(key))}]
            for attempt in range(3):
                answer = self.chat(messages, SEED + RETRY_STRIDE * attempt, temperature=options.get("temperature", 1.0),
                                   reasoning_effort=options.get("reasoning_effort"))
                tags, _ = parse_tags(answer["content"], group)
                if tags is not None:
                    return {"key": key, "group": group, "tags": tags, "seconds": answer.get("seconds"),
                            "usage": answer.get("usage")}
            return {"key": key, "group": group, "tags": None}

        done = self.done(variant, lambda j: (j["key"], j["group"]))
        self.run(variant, [(k, g) for k in keys for g in TAG_GROUPS if (k, g) not in done], ask)

    def final(self, keys):
        def coders(keys, groups):
            for name, seed in CODER_SEEDS.items():
                done = self.done(name, lambda j: (j["key"], j["group"]))
                self.run(name, [(k, g) for k in keys for g in groups if (k, g) not in done],
                         lambda kg, seed=seed: self.coder(*kg, seed))

        def tiebreaks(keys, groups):
            a, b = self.done("coder_a", lambda j: (j["key"], j["group"])), self.done("coder_b", lambda j: (j["key"], j["group"]))
            done = self.done("tiebreak", lambda j: (j["key"], j["group"]))
            self.run("tiebreak", [(k, g) for k in keys for g in groups if (k, g) in a and (k, g) in b and (k, g) not in done],
                     lambda kg: self.tiebreak(*kg, a[kg], b[kg]))

        coders(keys, ["literature_type", "esm_traits"])
        tiebreaks(keys, ["literature_type", "esm_traits"])
        t = self.done("tiebreak", lambda j: (j["key"], j["group"]))
        esm = [k for k in keys if (k, "literature_type") in t and (k, "esm_traits") in t
               and "study" in t[(k, "literature_type")]["tags"] and "claims-esm" in t[(k, "esm_traits")]["tags"]]
        print(f"ESM studies: {len(esm)}", flush=True)
        coders(esm, ["protocol"])
        tiebreaks(esm, ["protocol"])
        done = self.done("recall", lambda j: j["key"])
        self.run("recall", [k for k in esm if k not in done], self.recall)


def strip_thinking(content: str) -> str:
    return re.sub(r"<think>.*?</think>", "", content or "", flags=re.S).strip()


def parse_tags(content: str, group: str):
    """(valid tags the answer named, names outside the group's list); (None, []) when there is no tag list."""
    try:
        parsed = json_repair.loads(strip_thinking(content))
    except Exception:
        return None, []
    if isinstance(parsed, list):
        parsed = next((p for p in parsed if isinstance(p, dict) and "tags" in p), {})
    if not isinstance(parsed, dict) or not isinstance(parsed.get("tags"), list):
        return None, []
    names = P.key_to_name(group)
    named = [str(t).strip() for t in parsed["tags"]]
    return (sorted({names[t.lower()] for t in named if t.lower() in names}),
            sorted({t for t in named if t.lower() not in names}))


def parse_evidence(content: str, group: str):
    tags, _ = parse_tags(content, group)
    try:
        evidence = json_repair.loads(strip_thinking(content)).get("evidence") or {}
    except Exception:
        evidence = {}
    names = P.key_to_name(group)
    return tags, {names[k.lower()]: str(v) for k, v in evidence.items() if isinstance(k, str) and k.lower() in names}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", choices=["votes", "final", "experiment"])
    parser.add_argument("--variant", choices=[*EXPERIMENTS, "recall_single", "recall_reworded", "recall_reworded_items"],
                        help="for experiment: the configuration to run")
    parser.add_argument("--pdfs", type=Path, required=True, help="folder of <key>.pdf files")
    parser.add_argument("--out", type=Path, default=ROOT / "rerun", help="where the logs go (default: rerun/)")
    parser.add_argument("--base-url", default="http://127.0.0.1:8088/v1", help="OpenAI-compatible server")
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--node", default="node")
    parser.add_argument("--keys", nargs="*", help="papers to run (default: all of data/qwen_tags.csv)")
    args = parser.parse_args()
    classifier = Classifier(args)
    if args.run == "experiment":
        if not args.keys or not args.variant:
            parser.error("experiment needs --variant and --keys")
        classifier.experiment(args.keys, args.variant)
    else:
        getattr(classifier, args.run)(args.keys or list(classifier.papers.index))


if __name__ == "__main__":
    main()
