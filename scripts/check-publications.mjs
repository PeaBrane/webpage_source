// Run after hugo --minify, optionally passing the build directory.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const site = fileURLToPath(new URL('../', import.meta.url));
const build = resolve(site, process.argv[2] ?? 'public');
const groups = JSON.parse(readFileSync(join(site, 'data/publications.json')));
const html = readFileSync(join(build, 'publications/index.html'), 'utf8');
const index = JSON.parse(readFileSync(join(build, 'index.json')));
const papers = groups.flatMap(g => g.papers);
const ids = new Set(papers.map(p => p.id));
const seen = new Map();
const rows = new Map();
for (const [, id, terms, body] of html.matchAll(/<li class="?paper"? id="?([\w-]+)"? data-terms="([^"]*)">([\s\S]*?)<\/li>/g)) {
    assert(!rows.has(id), `Duplicate anchor ${id}`);
    rows.set(id, { body, terms: terms.replaceAll('&amp;', '&') });
}
assert.equal(ids.size, papers.length, 'Duplicate paper ID');
assert.equal(rows.size, papers.length, 'Catalog count differs from build');

for (const p of papers) {
    const row = rows.get(p.id);
    assert(row, `Missing entry ${p.id}`);
    const hits = index.filter(i => i.permalink.endsWith('/publications/#' + p.id));
    assert.equal(hits.length, 1, `Search entry count for ${p.id}`);
    assert.equal(hits[0].title, p.title);
    assert(p.note?.trim(), `Describe the result for ${p.id} in one or two short sentences`);
    const notes = [...row.body.matchAll(/<p class="?paper-note"?>([\s\S]*?)<\/p>/g)];
    assert.equal(notes.length, 1, `Expected one description for ${p.id}`);
    const description = notes[0][1].replace(/&#(\d+);/g, (_, code) => String.fromCodePoint(Number(code)))
        .replaceAll('&lt;', '<').replaceAll('&gt;', '>').replaceAll('&amp;', '&');
    assert.equal(description, p.note, `Stale description for ${p.id}`);
    assert(hits[0].content.includes(p.note), `Description missing from search for ${p.id}`);
    const links = [...row.body.matchAll(/\bhref=["']?([^\s"'<>]+)/g)].map(m => m[1].replaceAll('&amp;', '&'));
    const editions = (p.editions ?? []).map(e => e.url);
    const arxiv = p.arxiv && 'https://arxiv.org/abs/' + p.arxiv;
    const doi = p.doi && 'https://doi.org/' + p.doi;
    assert(p.pdf || arxiv || doi, `Missing main link for ${p.id}`);
    assert.equal(links[0], p.pdf || arxiv || doi, `Wrong primary link for ${p.id}`);
    for (const url of [doi, arxiv, ...editions].filter(Boolean)) {
        const u = new URL(url);
        assert(u.protocol === 'https:' && !u.username && !u.password && !u.search, `Check public URL for ${p.id}`);
        assert(links.includes(url), `Missing edition link for ${p.id}: ${url}`);
        const term = url === arxiv ? p.arxiv : url === doi ? p.doi : url;
        assert(row.terms.includes(term), `Edition missing from catalog filter for ${p.id}`);
        assert(hits[0].content.includes(term), `Edition missing from site search for ${p.id}`);
        assert(!seen.has(url), `Edition repeated on ${seen.get(url)} and ${p.id}`);
        seen.set(url, p.id);
    }
    const proofs = p.lean ?? [];
    assert(Array.isArray(proofs), `Invalid list of Lean proofs on ${p.id}`);
    assert.equal(new Set(proofs.map(d => d.url)).size, proofs.length, `Duplicate Lean link on ${p.id}`);
    for (const { theorem, declaration, url } of proofs) {
        const pinned = /^https:\/\/github\.com\/[\w.-]+\/[\w.-]+\/blob\/[a-f0-9]{40}\/[\w./-]+\.lean#L(\d+)-L(\d+)$/.exec(url);
        assert(pinned && +pinned[1] > 0 && +pinned[2] >= +pinned[1], `Unpinned Lean proof on ${p.id}`);
        assert(links.includes(url) && row.body.includes('Lean · ' + theorem), `Missing Lean proof on ${p.id}`);
        assert(declaration && row.terms.includes(declaration) && hits[0].content.includes(declaration),
            `Lean declaration missing from search on ${p.id}`);
    }
    if (p.video) {
        const { url, label } = p.video;
        const target = new URL(url);
        assert(target.protocol === 'https:' && !target.username && !target.password, `Check video URL for ${p.id}`);
        assert(label && links.includes(url) && row.body.includes(label), `Missing video link on ${p.id}`);
    }
    if (p.related) assert(ids.has(p.related.id) && links.includes('#' + p.related.id), `Broken reference on ${p.id}`);
    if (!p.pdf) continue;
    assert(/^\/files\/(?:papers\/)?[\w-][\w.-]*\.pdf$/.test(p.pdf), `Unexpected file path for ${p.id}`);
    assert(links.filter(l => l === p.pdf).length >= 2, `Missing direct PDF link on ${p.id}`);
    const pdf = readFileSync(join(site, 'static', p.pdf));
    assert(pdf.subarray(0, 5).equals(Buffer.from('%PDF-')), `Incorrect file type on ${p.id}`);
    assert(pdf.equals(readFileSync(join(build, p.pdf))), `Stale PDF on ${p.id}`);
}
console.log(`${papers.length} papers, ${papers.filter(p => p.pdf).length} PDFs, ${seen.size} external records verified against build`);
