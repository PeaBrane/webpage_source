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
const base = 'https://peabrane.github.io';
const sitemap = readFileSync(join(build, 'sitemap.xml'), 'utf8');
const urls = [...sitemap.matchAll(/<loc>([^<]+)<\/loc>/g)].map(m => m[1]);
const pages = new Set(papers.map(p => p.page));
assert.equal(pages.size, papers.length, 'Duplicate paper page');
assert.deepEqual(JSON.parse(readFileSync(join(build, 'publications/index.json'))), groups,
    'The machine-readable catalog does not match the source');
assert.equal(index.filter(i => i.kind === 'paper').length, papers.length, 'Paper search index mismatch');

// Hugo may omit quotes and collapse whitespace when minifying a page.
function text(s) {
    return s.replace(/&#(\d+);/g, (_, code) => String.fromCodePoint(Number(code)))
        .replaceAll('&quot;', '"').replaceAll('&lt;', '<').replaceAll('&gt;', '>').replaceAll('&amp;', '&')
        .replace(/\s+/g, ' ').trim();
}

function checkPage(p) {
    const url = base + p.page;
    assert(/^\/(?:publications|files(?:\/papers)?)\/[\w-]+\.html$/.test(p.page), url);
    assert.equal(urls.filter(u => u === url).length, 1, 'Sitemap entry missing or duplicated for ' + url);
    const page = readFileSync(join(build, p.page), 'utf8');
    const attrs = [...page.matchAll(/<meta name="?([\w-]+)"? content=(?:"([^"]*)"|'([^']*)'|([^ >]+))/g)];
    const values = key => attrs.filter(m => m[1] === key).map(m => text(m[2] ?? m[3] ?? m[4]));
    const tag = (key, value) => assert.deepEqual(values(key), value ? [value] : [], key + ' on ' + url);
    tag('robots', 'index, follow');
    tag('citation_title', p.title);
    tag('citation_publication_date', p.date.replaceAll('-', '/'));
    tag('citation_abstract_html_url', url);
    tag('citation_abstract', p.abstract.replace(/\s+/g, ' ').trim());
    tag('citation_pdf_url', p.pdf && base + p.pdf);
    tag('citation_doi', !p.revised && p.doi);
    tag('citation_arxiv_id', !p.revised && p.arxiv);
    assert.deepEqual(values('citation_author'), p.authors);
    assert.equal(page.match(/<link rel="?canonical"? href="?([^" >]+)/)?.[1], url);
    assert.equal(text(page.match(/<h1>(.*?)<\/h1>/s)?.[1] ?? ''), p.title);
    assert(p.abstract?.trim() && p.authors?.length && p.keywords?.length, 'Incomplete metadata on ' + url);
    const body = page.split('<article')[1].split('</article>')[0];
    const visible = text(body.replace(/<[^>]+>/g, ' '));
    for (const field of [p.abstract, p.note, ...p.authors, ...p.keywords]) {
        assert(visible.includes(field.replace(/\s+/g, ' ').trim()), 'Missing visible text on ' + url + ' — ' + field.slice(0, 52));
    }
    const links = [...body.matchAll(/\bhref="?([^\s">]+)/g)].map(m => m[1]);
    assert(links.includes('/publications/#' + p.id), 'Catalog return link missing for ' + p.id);
    if (p.pdf) {
        assert.equal(new URL('.', url).href, new URL('.', base + p.pdf).href, 'PDF must share its page directory');
        assert(links.includes(p.pdf), 'No PDF link on ' + url);
    }
    if (p.related) assert(links.includes(papers.find(other => other.id === p.related.id)?.page), 'Missing companion for ' + p.id);
    for (const link of links.filter(l => l.endsWith('.html') && l.startsWith('/'))) {
        assert(pages.has(link), 'Broken related paper ' + link);
    }
    const schemas = [...page.matchAll(/<script type="?application\/ld\+json"?>(.*?)<\/script>/gs)].map(m => JSON.parse(m[1]));
    const article = schemas.find(d => d['@type'] === 'ScholarlyArticle');
    assert(article && !schemas.some(d => d['@type'] === 'BlogPosting'), 'Wrong schema on ' + url);
    assert.equal(article.url, url);
    assert.equal(article.name, p.title);
    assert.equal(article.datePublished, p.date);
    assert.equal(article.abstract, p.abstract);
    assert.deepEqual(article.author.map(a => a.name), p.authors);
    assert.deepEqual(article.keywords, p.keywords);
    return links;
}

for (const [, id, terms, body] of html.matchAll(/<li class="?paper"? id="?([\w-]+)"? data-terms="([^"]*)">([\s\S]*?)<\/li>/g)) {
    assert(!rows.has(id), `Duplicate anchor ${id}`);
    rows.set(id, { body, terms: terms.replaceAll('&amp;', '&') });
}
assert.equal(ids.size, papers.length, 'Duplicate paper ID');
assert.equal(rows.size, papers.length, 'Catalog count differs from build');

for (const p of papers) {
    const row = rows.get(p.id);
    assert(row, `Missing entry ${p.id}`);
    const pageLinks = checkPage(p);
    const hits = index.filter(i => i.permalink === base + p.page);
    assert.equal(hits.length, 1, `Search entry count for ${p.id}`);
    assert.equal(hits[0].title, p.title);
    assert(hits[0].content.includes(p.abstract), 'Abstract missing from search for ' + p.id);
    for (const keyword of p.keywords) {
        assert(text(row.terms).includes(keyword) && hits[0].content.includes(keyword),
            'Keyword missing from filter or search for ' + p.id + ' — ' + keyword);
    }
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
    assert.equal(links[0], p.page, `Wrong primary link for ${p.id}`);
    for (const url of [doi, arxiv, ...editions].filter(Boolean)) {
        const u = new URL(url);
        assert(u.protocol === 'https:' && !u.username && !u.password && !u.search, `Check public URL for ${p.id}`);
        assert(links.includes(url), `Missing edition link for ${p.id}: ${url}`);
        assert(pageLinks.includes(url), 'Edition missing from paper page for ' + p.id);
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
    assert(links.includes(p.pdf), `Missing direct PDF link on ${p.id}`);
    const pdf = readFileSync(join(site, 'static', p.pdf));
    assert(pdf.subarray(0, 5).equals(Buffer.from('%PDF-')), `Incorrect file type on ${p.id}`);
    assert(pdf.equals(readFileSync(join(build, p.pdf))), `Stale PDF on ${p.id}`);
}
console.log(`${papers.length} papers, ${papers.filter(p => p.pdf).length} PDFs, ${seen.size} external records verified against build`);
