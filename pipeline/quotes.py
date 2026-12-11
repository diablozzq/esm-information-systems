"""Checks a model's quoted evidence against the paper's PDF.

The PDF's pages are read with xberg and matched by quotes/verify_quotes.cjs: exact normalized wording, else the best
window scoring at least 0.92 (a transcription slip, not a different passage). A quote it cannot place gets a second
look on the same page text with punctuation and case stripped (rapidfuzz partial ratio at the same bar), or counts as
anchored when it shares a verbatim run of at least ten words with the page.
"""

import json
import re
import subprocess
import uuid
from difflib import SequenceMatcher
from pathlib import Path

from rapidfuzz import fuzz

HERE = Path(__file__).resolve().parent
FOUND = ("exact", "near", "normalized", "anchored")
MIN_VERBATIM_WORDS = 10


class QuoteChecker:
    def __init__(self, pdfs: Path, work: Path, node: str = "node"):
        self.pdfs, self.pages, self.work, self.node = pdfs, work / "pages", work, node
        self.pages.mkdir(parents=True, exist_ok=True)

    def check(self, requests: list) -> dict:
        """[(id, key, quote)] -> {id: {"status", "score", "page", "text"}}."""
        if not requests:
            return {}
        tag = uuid.uuid4().hex  # one file pair per call: coders verify from two threads at once
        req, res = self.work / f"_verify_req_{tag}.jsonl", self.work / f"_verify_res_{tag}.jsonl"
        with req.open("w", encoding="utf-8", newline="\n") as f:
            for i, key, quote in requests:
                f.write(json.dumps({"id": i, "pdf": str(self.pdfs / f"{key}.pdf"), "quote": quote}) + "\n")
        try:
            done = subprocess.run([self.node, str(HERE / "quotes" / "verify_quotes.cjs"), str(req), str(res),
                                   str(self.pages)], capture_output=True, text=True)
            if done.returncode:
                raise RuntimeError(done.stderr[-2000:])
            out = {r["id"]: r for r in map(json.loads, res.read_text(encoding="utf-8").splitlines())}
        finally:
            req.unlink(missing_ok=True)
            res.unlink(missing_ok=True)
        for i, key, quote in requests:
            if out.get(i, {}).get("status") in ("not-found", "no-text"):
                out[i] = self.normalized_match(key, quote) or out[i]
        return out

    def page_texts(self, key: str) -> list:
        path = self.pages / f"{key}.json"
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else []

    def normalized_match(self, key: str, quote: str):
        """Catches what curly quotes, ligatures and column breaks hide from the matcher; a paraphrase or an invented
        quote still scores well below the bar."""
        q = words(quote)
        if len(q) < 12:
            return None
        best, run = None, None
        qw = q.split()
        for page in self.page_texts(key):
            text = words(page["content"])
            hit = fuzz.partial_ratio_alignment(q, text)
            if hit and (best is None or hit.score > best[0]):
                best = (hit.score, page["pageNumber"], text[hit.dest_start:hit.dest_end])
            tw = text.split()
            m = SequenceMatcher(None, qw, tw, autojunk=False).find_longest_match(0, len(qw), 0, len(tw))
            if run is None or m.size > run[0]:
                run = (m.size, page["pageNumber"], " ".join(tw[m.b:m.b + m.size]))
        if best and best[0] >= 92:
            return {"status": "normalized", "score": best[0] / 100, "page": best[1], "text": best[2]}
        if run and run[0] >= MIN_VERBATIM_WORDS:
            return {"status": "anchored", "score": run[0] / len(qw), "page": run[1], "text": run[2]}
        return None


def words(text: str) -> str:
    return re.sub(r"[^0-9a-z]+", " ", text.casefold()).strip()
