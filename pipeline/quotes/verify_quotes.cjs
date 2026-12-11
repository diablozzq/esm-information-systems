// Places model-quoted evidence in the paper's PDF: pages read by xberg, matched by quote-match.js (compiled from
// the Reviewer project, MIT licence): exact normalized wording, else a window scoring >= 0.92.
//
//   node verify_quotes.cjs <requests.jsonl> <results.jsonl> <page-cache-dir>
//   request: {"id": ..., "pdf": "<path>", "quote": "..."}
//   result:  {"id": ..., "status": "exact"|"near"|"not-found"|"no-text", "score": n, "page": n, "text": "..."}

const fs = require('node:fs');
const path = require('node:path');
const { exactPage, bestWindowInPages, QUOTE_TYPO_SCORE } = require('./quote-match.js');
const { extract, ExtractInputKind } = require('@xberg-io/xberg');

async function pages(pdf, cacheDir) {
    const cached = path.join(cacheDir, path.basename(pdf, '.pdf') + '.json');
    if (fs.existsSync(cached)) return JSON.parse(fs.readFileSync(cached, 'utf8'));
    const out = await extract({ kind: ExtractInputKind.Uri, uri: pdf }, { pages: { extractPages: true, insertPageMarkers: false } });
    const doc = out.results?.[0];
    const result = doc?.pages?.length ? doc.pages.map(p => ({ pageNumber: p.pageNumber, content: p.content }))
        : doc?.content ? [{ pageNumber: 1, content: doc.content }] : [];
    fs.writeFileSync(cached, JSON.stringify(result));
    return result;
}

(async () => {
    const [requests, results, cacheDir] = process.argv.slice(2);
    fs.mkdirSync(cacheDir, { recursive: true });
    const lines = fs.readFileSync(requests, 'utf8').split('\n').filter(Boolean).map(l => JSON.parse(l));
    const out = [];
    for (const r of lines) {
        let p;
        try { p = await pages(r.pdf, cacheDir); } catch (e) { p = []; }
        if (!p.length) { out.push({ id: r.id, status: 'no-text', score: 0 }); continue; }
        const exact = exactPage(r.quote, p);
        if (exact) { out.push({ id: r.id, status: 'exact', score: 1, page: exact.pageNumber }); continue; }
        const w = bestWindowInPages(r.quote, p);
        out.push(w && w.score >= QUOTE_TYPO_SCORE
            ? { id: r.id, status: 'near', score: w.score, page: w.pageNumber, text: w.text }
            : { id: r.id, status: 'not-found', score: w ? w.score : 0, page: w?.pageNumber, text: w?.text });
    }
    fs.writeFileSync(results, out.map(o => JSON.stringify(o)).join('\n') + '\n');
})();
