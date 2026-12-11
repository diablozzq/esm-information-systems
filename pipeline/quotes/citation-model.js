"use strict";
// The editor-neutral vocabulary for citation auditing: both clients produce
// the same two shapes, so every rule below the extraction layer is shared.
Object.defineProperty(exports, "__esModule", { value: true });
exports.parseZoteroItemUri = parseZoteroItemUri;
exports.zoteroSelectUri = zoteroSelectUri;
exports.zoteroOpenUri = zoteroOpenUri;
exports.stripDiacritics = stripDiacritics;
exports.normalizeText = normalizeText;
exports.surnameOf = surnameOf;
exports.yearOf = yearOf;
exports.levenshtein = levenshtein;
exports.similarity = similarity;
exports.entryLabel = entryLabel;
exports.occurrenceLabel = occurrenceLabel;
exports.entryMatchesInline = entryMatchesInline;
exports.referenceMatchScore = referenceMatchScore;
exports.nearestKey = nearestKey;
exports.entryFingerprint = entryFingerprint;
const ZOTERO_ITEM_URI = /^https?:\/\/zotero\.org\/(users|groups)\/(.+?)\/items\/([A-Za-z0-9]+)\/?$/i;
/** The library and item key a Zotero item URI names, or null for anything
 * else. Fields record items as web addresses - the only stable identity the
 * document carries: the numeric `id` beside them is local to the exporting
 * library. */
function parseZoteroItemUri(uri) {
    const match = ZOTERO_ITEM_URI.exec(String(uri || '').trim());
    if (!match)
        return null;
    // A group keeps its id, because the same item key exists in other
    // libraries. A personal library is addressed as `library` whatever user id
    // the export recorded, which is how Zotero names the one it has open.
    return { library: /^groups$/i.test(match[1]) ? `groups/${match[2]}` : 'library', key: match[3] };
}
/** The `zotero://` link that opens one item in Zotero desktop, or ''. */
function zoteroSelectUri(uri) {
    const item = parseZoteroItemUri(uri);
    return item ? `zotero://select/${item.library}/items/${item.key}` : '';
}
/** The `zotero://` link that opens a reference's PDF at a page, or '' where it
 * names no attachment. `open-pdf` (not `open`): the one older Zoteros answer
 * to. The page is one-based and physical - Zotero turns `?page=N` into
 * `pageIndex: N - 1`, xberg's own numbering. The key must be the attachment's
 * own: the handler silently drops a link built from the work's item key. */
function zoteroOpenUri(target) {
    const attachment = target?.attachment;
    if (!attachment?.key)
        return '';
    const library = /^groups\/[^/]+$/i.test(attachment.library || '') ? attachment.library : 'library';
    const page = Number(target?.page);
    const at = Number.isInteger(page) && page > 0 ? `?page=${page}` : '';
    return `zotero://open-pdf/${library}/items/${attachment.key}${at}`;
}
const DIACRITICS = /[̀-ͯ]/g;
function stripDiacritics(value) {
    // Compatibility decomposition also expands typographic ligatures commonly
    // emitted by PDF extractors (for example, `ﬁ` to `fi`). They are a
    // typesetting difference, not a difference in quoted wording.
    return String(value || '').normalize('NFKD').replace(DIACRITICS, '');
}
/** Lowercase, unaccented, punctuation-free form used for every comparison. */
function normalizeText(value) {
    return stripDiacritics(value).toLowerCase().replace(/[^a-z0-9]+/g, ' ').trim();
}
function surnameOf(name) {
    const value = String(name || '').replace(/[{}\\]/g, '').trim();
    if (!value)
        return '';
    if (value.includes(','))
        return value.split(',')[0].trim();
    // "van der Berg" and "de la Cruz" keep their particles, which is what makes
    // the surname comparable with how the same author is cited in the text.
    // The particle must have a name after it, so "Jan van der Berg" and the
    // bare surname "van der Berg" both reduce to the same "van der Berg".
    const parts = value.split(/\s+/);
    const particle = parts.findIndex((part, index) => index < parts.length - 1
        && /^(van|von|der|den|de|del|della|di|da|dos|du|la|le|el|al|bin|ibn|st\.?)$/i.test(part));
    return (particle >= 0 ? parts.slice(particle) : parts.slice(-1)).join(' ');
}
function yearOf(value) {
    return /(\d{4})/.exec(String(value || ''))?.[1] ?? '';
}
function levenshtein(left, right) {
    if (left === right)
        return 0;
    if (!left.length || !right.length)
        return Math.max(left.length, right.length);
    let previous = Array.from({ length: right.length + 1 }, (_unused, index) => index);
    for (let row = 1; row <= left.length; row++) {
        const current = [row];
        for (let column = 1; column <= right.length; column++) {
            current[column] = Math.min(previous[column] + 1, current[column - 1] + 1, previous[column - 1] + (left[row - 1] === right[column - 1] ? 0 : 1));
        }
        previous = current;
    }
    return previous[right.length];
}
/** 1 for identical strings, 0 for nothing in common. */
function similarity(left, right) {
    const a = normalizeText(left).replace(/\s+/g, '');
    const b = normalizeText(right).replace(/\s+/g, '');
    if (!a && !b)
        return 1;
    const longest = Math.max(a.length, b.length);
    return longest ? 1 - levenshtein(a, b) / longest : 0;
}
function entryLabel(entry) {
    const authors = entry.authors.length
        ? entry.authors.length > 2 ? `${entry.authors[0]} et al.` : entry.authors.join(' & ')
        : '';
    const year = entry.year ? ` (${entry.year})` : '';
    const title = entry.title ? ` ${entry.title}` : '';
    const label = `${authors}${year}${title}`.trim();
    return label || entry.key || entry.rawText.slice(0, 80);
}
function occurrenceLabel(occurrence) {
    const text = occurrence.rawText.replace(/\s+/g, ' ').trim();
    return text.length > 90 ? `${text.slice(0, 87)}…` : text;
}
/**
 * Whether an inline citation names the same work as an entry: one shared
 * surname and the same year. Deliberately strict - an uncertain match is left
 * for the LLM pass rather than guessed at here.
 */
function entryMatchesInline(entry, occurrence) {
    const year = occurrence.year;
    if (!year || !entry.year || entry.year !== year.replace(/[a-z]$/i, ''))
        return false;
    const surnames = (occurrence.authors ?? []).map(normalizeText).filter(Boolean);
    if (!surnames.length)
        return false;
    const entrySurnames = entry.authors.map(normalizeText);
    return surnames.some(surname => entrySurnames.some(candidate => candidate === surname
        || candidate.split(' ').includes(surname)));
}
const CITATION_STOPWORDS = new Set([
    'and', 'the', 'of', 'in', 'on', 'for', 'et', 'al', 'see', 'with', 'an', 'to', 'from', 'by',
    'vol', 'no', 'pp', 'eds', 'ed', 'http', 'https', 'www', 'com', 'org', 'doi',
]);
function contentTokens(value) {
    return normalizeText(value).split(' ').filter(token => token.length > 1 && !CITATION_STOPWORDS.has(token));
}
/** How much of a citation's own wording the entry already contains. Edit
 * distance cannot see this: a dozen characters against a hundred and fifty
 * reads as no match however completely the entry contains it. Every word the
 * citation chose in the entry is what identifies the work; two matching words
 * are the floor, so a bare year - or one common word and a year - identifies nothing. */
function containment(citation, entry) {
    const wanted = new Set(contentTokens(citation));
    if (wanted.size < 2)
        return 0;
    const held = new Set(contentTokens(entry));
    let found = 0;
    for (const token of wanted)
        if (held.has(token))
            found += 1;
    return found >= 2 ? found / wanted.size : 0;
}
/** How close a citation that resolved to nothing is to a reference nothing
 * cites. Four ways the same work can be written down, and a citation only has
 * to be recognisable one of them: the key, the surname and year, the citation
 * as written against the entry as printed, and the containment above - the
 * best decides. Author and year count together: either alone is a coincidence.
 *
 * The containment measure is what carries a Word reference list - entries with
 * no key and often no readable author - and it compares against the entry as
 * printed, not the label built from its (misparsed) metadata. */
function referenceMatchScore(entry, occurrence) {
    const byKey = Math.max(0, ...occurrence.keys.filter(Boolean).map(key => Math.max(entry.key ? similarity(key, entry.key) : 0, similarity(key, `${entry.authors[0] ?? ''}${entry.year ?? ''}`))));
    const surnames = (occurrence.authors ?? []).filter(Boolean);
    const bySurname = Math.max(0, ...surnames.flatMap(name => entry.authors.map(author => similarity(name, author))));
    const byYear = occurrence.year && entry.year
        ? similarity(occurrence.year.replace(/[a-z]$/i, ''), entry.year) : 0;
    const byMetadata = surnames.length && occurrence.year ? bySurname * 0.7 + byYear * 0.3 : 0;
    return Math.max(byKey, byMetadata, similarity(occurrence.rawText, entry.rawText), containment(occurrence.rawText, entry.rawText));
}
/** The closest bibliography key to a key that is not in the bibliography. The
 * edit budget scales with key length; a suggestion is only ever offered for a
 * key already known to be absent, so a loose match costs nothing but a hint. */
function nearestKey(key, candidates, maxEdits) {
    const normalized = normalizeText(key).replace(/\s+/g, '');
    const budget = maxEdits ?? Math.max(2, Math.floor(normalized.length / 8));
    let best = null;
    for (const candidate of candidates) {
        const distance = levenshtein(normalized, normalizeText(candidate).replace(/\s+/g, ''));
        if (distance <= budget && (!best || distance < best.distance)) {
            best = { key: candidate, distance, score: similarity(key, candidate) };
        }
    }
    return best;
}
function entryFingerprint(entry) {
    const title = normalizeText(entry.title ?? '');
    if (title)
        return `${title}|${entry.year ?? ''}`;
    return `${entry.authors.map(normalizeText).sort().join('+')}|${entry.year ?? ''}|${normalizeText(entry.rawText).slice(0, 60)}`;
}
//# sourceMappingURL=citation-model.js.map