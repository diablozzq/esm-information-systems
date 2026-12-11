"use strict";
// Finding one quotation in the pages of the source it cites: the answer has to
// survive the differences that make a quotation worth checking (a dropped word,
// a changed tense, an OCR'd ligature), so a window that matches 92% of a
// quotation's characters is the same passage badly transcribed. The passage is
// located before it is scored: the quotation's rarer words say where to look.
Object.defineProperty(exports, "__esModule", { value: true });
exports.quoteWords = exports.QUOTE_TYPO_SCORE = void 0;
exports.sourceWording = sourceWording;
exports.bestWindowOnPage = bestWindowOnPage;
exports.exactPage = exactPage;
exports.bestWindowInPages = bestWindowInPages;
const citation_model_1 = require("./citation-model");
/** How much of a quotation's wording a window must reproduce before the two
 * are the same passage badly transcribed rather than two different passages.
 * Also where the search stops: a window this close is the answer, and the pages
 * after it are not going to produce a different verdict. */
exports.QUOTE_TYPO_SCORE = 0.92;
/** How many of the quotation's words are used to locate it: the rarest first,
 * and more than one, because the rarest word is exactly the one a mis-typed
 * quotation is likely to have got wrong. */
const MAX_ANCHOR_WORDS = 6;
/** A guard on a quotation made entirely of words the page repeats. */
const MAX_CANDIDATE_STARTS = 400;
/** A layout fragment is never allowed to account for a large part of a quote:
 * a long run of intervening prose is evidence that these are two different
 * passages, not page furniture inserted into one passage by the PDF reading
 * order. */
const MAX_SINGLE_LAYOUT_INTRUSION_WORDS = 2;
const MAX_LAYOUT_INTRUSION_WORDS_PER_GAP = 24;
const MIN_LAYOUT_TOLERANT_QUOTE_WORDS = 6;
const quoteWords = (value) => (0, citation_model_1.normalizeText)(value).split(/\s+/).filter(Boolean);
exports.quoteWords = quoteWords;
const isAdjacentPageSpan = (page) => typeof page.secondContent === 'string';
function adjacentPageSpans(pages) {
    const spans = [];
    for (let index = 0; index + 1 < pages.length; index += 1) {
        const first = pages[index];
        const second = pages[index + 1];
        // Do not join unrelated or missing pages merely because the extractor
        // returned them next to one another.
        if (second.pageNumber !== first.pageNumber + 1)
            continue;
        spans.push({ pageNumber: first.pageNumber, content: `${first.content}\n${second.content}`,
            secondPageNumber: second.pageNumber, secondContent: second.content });
    }
    return spans;
}
const LINE_BREAK_HYPHEN = /(\p{L}+)-[ \t]*\r?\n[ \t]*(\p{L}+)/gu;
/** The source's wording as a writer would paste it back in: PDF lines are
 * rejoined here, where the page slice is taken, rather than in each client.
 * A word split at a line break is put back together, but "well-known" broken at
 * its own hyphen is not one word - the quotation decides between them, and
 * failing that the halves are joined, because a hyphen at the end of a line is
 * far more often the typesetter's than the author's. */
function sourceWording(raw, quote = '') {
    const quoted = (0, exports.quoteWords)(quote);
    const adjacent = (left, right) => quoted
        .some((word, index) => word === left && quoted[index + 1] === right);
    return String(raw || '')
        .replace(LINE_BREAK_HYPHEN, (_whole, left, right) => {
        const [joined] = (0, exports.quoteWords)(`${left}${right}`);
        const halves = (0, exports.quoteWords)(`${left} ${right}`);
        if (joined && quoted.includes(joined))
            return `${left}${right}`;
        if (halves.length === 2 && adjacent(halves[0], halves[1]))
            return `${left}-${right}`;
        return `${left}${right}`;
    })
        .replace(/\s+/g, ' ')
        .trim();
}
function tokensOf(page) {
    return [...page.matchAll(/[\p{L}\p{N}]+/gu)]
        .map(match => ({ value: (0, citation_model_1.normalizeText)(match[0]), start: match.index, end: match.index + match[0].length }))
        .filter(token => token.value);
}
/** True when xberg placed a complete, foreign line between two adjacent words
 * of prose: multi-column PDFs can emit a heading or a fragment from the
 * neighbouring column in the middle of a sentence. Requiring a line boundary
 * on both sides is deliberately strict - inline source wording (most
 * importantly modifiers such as "not") must never be discarded as layout. */
function isWholeLineIntrusion(page, left, right) {
    const between = page.slice(left.end, right.start);
    return /^[^\p{L}\p{N}\r\n]*\r?\n(?:[^\r\n]+\r?\n)+[ \t]*$/u.test(between);
}
/** Match exact quotation words while tolerating a small number of complete
 * lines injected by PDF reading order: the quotation still has to reproduce
 * every one of its words, in order - only page-only tokens may be skipped.
 * Runs before the substantially more expensive edit-distance search. */
function hasLayoutTolerantExactMatch(quote, page) {
    const wanted = (0, exports.quoteWords)(quote);
    const held = tokensOf(page);
    if (wanted.length < MIN_LAYOUT_TOLERANT_QUOTE_WORDS || held.length < wanted.length)
        return false;
    // Multi-column extraction can insert one or two complete foreign column
    // lines between every two lines of the wanted column. The match remains
    // exact because every quotation word must still occur in order.
    const allowedIntrusions = wanted.length * 3;
    for (let start = 0; start < held.length; start += 1) {
        if (held[start].value !== wanted[0])
            continue;
        let heldIndex = start;
        let intrusionWords = 0;
        let intrusionRuns = 0;
        let matched = true;
        for (let wantedIndex = 1; wantedIndex < wanted.length; wantedIndex += 1) {
            const next = heldIndex + 1;
            if (next < held.length && held[next].value === wanted[wantedIndex]) {
                heldIndex = next;
                continue;
            }
            let resumed = -1;
            const remaining = allowedIntrusions - intrusionWords;
            for (let skipped = 1; skipped <= Math.min(remaining, MAX_LAYOUT_INTRUSION_WORDS_PER_GAP)
                && next + skipped < held.length; skipped += 1) {
                const candidate = next + skipped;
                if (held[candidate].value === wanted[wantedIndex]
                    && isWholeLineIntrusion(page, held[heldIndex], held[candidate])) {
                    resumed = candidate;
                    intrusionWords += skipped;
                    intrusionRuns += 1;
                    break;
                }
                // In interleaved columns, a typeset line-break hyphen can put
                // foreign column lines between the two halves of one word:
                // `sched-`, other columns, then `uled`. Rejoin only when the
                // quotation itself supplies the complete word.
                if (`${held[next]?.value || ''}${held[candidate].value}` === wanted[wantedIndex]
                    && isWholeLineIntrusion(page, held[next], held[candidate])) {
                    resumed = candidate;
                    intrusionWords += Math.max(0, skipped - 1);
                    intrusionRuns += 1;
                    break;
                }
            }
            if (resumed < 0) {
                matched = false;
                break;
            }
            heldIndex = resumed;
        }
        // One large foreign block is evidence of two distinct passages. Many
        // repeated whole-line insertions are the signature of column order.
        if (matched && (intrusionRuns !== 1 || intrusionWords <= MAX_SINGLE_LAYOUT_INTRUSION_WORDS))
            return true;
    }
    return false;
}
function letterCounts(text) {
    const counts = new Map();
    for (const letter of text)
        counts.set(letter, (counts.get(letter) ?? 0) + 1);
    return counts;
}
/** Half the difference between two letter counts: a floor on their edit distance. */
function countsDistance(left, right) {
    let difference = 0;
    for (const [letter, count] of left)
        difference += Math.abs(count - (right.get(letter) ?? 0));
    for (const [letter, count] of right)
        if (!left.has(letter))
            difference += count;
    return difference / 2;
}
/** Where on this page the quotation could begin: each of the quotation's rarer
 * words, wherever the page holds it, implies a start - the word's position on
 * the page, less its position in the quotation. A word dropped or added before
 * it shifts that by a little, so each occurrence offers a small band, the same
 * slack the window sizes already allow for. */
function candidateStarts(wanted, held, slack) {
    const positions = new Map();
    held.forEach((token, index) => {
        const found = positions.get(token.value);
        if (found)
            found.push(index);
        else
            positions.set(token.value, [index]);
    });
    const anchors = wanted
        .map((value, index) => ({ index, hits: positions.get(value) ?? [], value }))
        .filter(anchor => anchor.hits.length)
        // Rarest on the page first, and longer words before shorter ones of
        // equal rarity: both are ways of saying "this one carries the most
        // information about where the passage is".
        .sort((left, right) => left.hits.length - right.hits.length || right.value.length - left.value.length)
        .slice(0, MAX_ANCHOR_WORDS);
    // Insertion order is anchor order, so the cap below keeps the offsets the
    // most informative words pointed at rather than an arbitrary few.
    const starts = new Set();
    for (const anchor of anchors) {
        for (const hit of anchor.hits) {
            for (let shift = -slack; shift <= slack; shift += 1) {
                const start = hit - anchor.index + shift;
                if (start >= 0 && start < held.length)
                    starts.add(start);
            }
        }
    }
    // Try a literal beginning first: considering a padded window first leaked
    // a word preceding the quotation into suggestions (the search stops at the typo threshold).
    return [...starts]
        .sort((left, right) => Number(held[right]?.value === wanted[0]) - Number(held[left]?.value === wanted[0]))
        .slice(0, MAX_CANDIDATE_STARTS);
}
/** The passage on this page that comes closest to the quotation, or null when
 * the page holds none of its words. Every candidate is considered: the first
 * window above the typo threshold may be a shortened prefix, and returning it
 * would offer an incomplete quotation as the replacement. */
function bestWindowOnPage(quote, page) {
    const wanted = (0, exports.quoteWords)(quote);
    const held = tokensOf(page);
    if (!wanted.length || !held.length)
        return null;
    const slack = Math.max(1, Math.ceil(wanted.length * 0.08));
    const expected = wanted.join(' ');
    const expectedLetters = letterCounts(expected);
    const smallest = Math.max(1, wanted.length - slack);
    const largest = wanted.length + slack;
    let best = null;
    const settled = () => best && { ...best, text: sourceWording(best.text, quote) };
    for (const start of candidateStarts(wanted, held, slack)) {
        for (let size = smallest; size <= Math.min(held.length - start, largest); size += 1) {
            const window = held.slice(start, start + size);
            const candidate = window.map(token => token.value).join(' ');
            // What the two passages are made of bounds how far apart they can
            // be: every insertion or deletion changes one letter count, every
            // substitution two, so half the difference between their letter
            // counts is a distance the edit distance cannot go below. Counting
            // letters is linear where the distance itself is quadratic, so a
            // window that cannot beat the best one found so far is dismissed
            // for the cost of reading it once.
            const floor = countsDistance(expectedLetters, letterCounts(candidate));
            const ceiling = 1 - floor / Math.max(expected.length, candidate.length, 1);
            if (best && ceiling <= best.score)
                continue;
            const distance = (0, citation_model_1.levenshtein)(expected, candidate);
            const score = 1 - distance / Math.max(expected.length, candidate.length, 1);
            if (!best || score > best.score) {
                best = { text: page.slice(window[0].start, window[window.length - 1].end), score };
            }
        }
    }
    return settled();
}
function exactPage(quote, pages) {
    const expected = (0, exports.quoteWords)(quote).join(' ');
    if (!expected)
        return null;
    return [...pages, ...adjacentPageSpans(pages)].find(page => {
        // Join words broken only because the PDF ended a typeset line. Keep a
        // newline after the joined word so column-intrusion detection can still
        // see the page's line structure.
        const dehyphenated = page.content.replace(LINE_BREAK_HYPHEN, (_whole, left, right) => `${left}${right}\n`);
        return (0, exports.quoteWords)(dehyphenated).join(' ').includes(expected)
            // Keep the original line order here: when columns are interleaved,
            // the line after `sched-` may belong to another column and must not
            // be joined to it. The tolerant matcher reconnects the later `uled`.
            || hasLayoutTolerantExactMatch(quote, page.content);
    }) ?? null;
}
/** The closest passage across a whole source, stopping at the first typo-close one. */
function bestWindowInPages(quote, pages) {
    let best = null;
    // Try each boundary before its individual pages. A sufficiently close
    // prefix at the bottom of one page must not pre-empt the complete passage
    // continuing at the top of the next.
    const searchable = [...adjacentPageSpans(pages), ...pages];
    for (const page of searchable) {
        const window = bestWindowOnPage(quote, page.content);
        if (!window)
            continue;
        // A passage wholly contained on the second half of a joined pair did
        // not cross the boundary; attribute it to that page, not its neighbour.
        const second = isAdjacentPageSpan(page)
            && (0, exports.quoteWords)(page.secondContent).join(' ').includes((0, exports.quoteWords)(window.text).join(' '));
        const pageNumber = second && isAdjacentPageSpan(page) ? page.secondPageNumber : page.pageNumber;
        if (!best || window.score > best.score)
            best = { ...window, pageNumber };
        if (best.score >= exports.QUOTE_TYPO_SCORE)
            return best;
    }
    return best;
}
//# sourceMappingURL=quote-match.js.map