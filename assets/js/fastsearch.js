// PaperMod loads this override after Fuse and the search form.
const input = document.getElementById('searchInput');
const results = document.getElementById('searchResults');
const box = document.getElementById('searchbox');
const statusLine = document.getElementById('search-status');
const more = document.getElementById('search-more');
const sections = { post: 'Project', comps: 'Music', poems: 'Poem', publications: 'Math Phys Corner', cv: 'CV' };
const batchSize = 20;
let search;
let timer;
let matches = [];

function showBatch() {
    const start = results.childElementCount;
    const batch = document.createDocumentFragment();
    for (const item of matches.slice(start, start + batchSize)) {
        const row = document.createElement('li');
        const label = document.createElement('span');
        label.className = 'result-type';
        const url = new URL(item.permalink, document.baseURI);
        const section = url.pathname.split('/')[1];
        label.textContent = item.kind === 'paper' ? 'Paper · ' + item.summary :
            sections[section] || 'Page';
        const link = document.createElement('a');
        link.href = item.permalink;
        link.append(label, item.title);
        row.append(link);
        batch.append(row);
    }
    results.append(batch);
    more.hidden = results.childElementCount >= matches.length;
}

function render() {
    clearTimeout(timer);
    timer = undefined;
    if (!search) return;
    const query = input.value.trim().replace(/^(?:https?:\/\/(?:dx\.)?doi\.org\/|doi:\s*)/i, '');
    matches = query ? search(query) : [];
    statusLine.textContent = !query ? '' : matches.length === 0 ? 'No results found.' :
        matches.length === 1 ? '1 result' : matches.length + ' results';
    results.replaceChildren();
    showBatch();
}

function loadIndex() {
    fetch('../index.json')
        .then(response => {
            if (!response.ok) throw new Error('Could not load the search index');
            return response.json();
        })
        .then(data => {
            const engine = new Fuse(data, {
                threshold: 0.18,
                ignoreLocation: true,
                keys: ['title', 'tags', 'summary', 'content']
            });
            search = query => {
                // Fuzzy matching would return hundreds of near-identical Zenodo identifiers.
                if (/^10\.\d{4,9}\/\S+$/.test(query)) {
                    const doi = query.toLowerCase();
                    return data.filter(item => item.kind === 'paper' && item.content.toLowerCase().includes(doi));
                }
                return engine.search(query).map(match => match.item);
            };
            render();
        })
        .catch(() => { statusLine.textContent = 'Search is unavailable. Reload the page to try again.'; });
}
input.addEventListener('input', event => {
    clearTimeout(timer);
    timer = undefined;
    if (!search || event.isComposing) return;
    if (!input.value.trim()) return render();
    more.hidden = true;
    timer = setTimeout(render, 120);
});
more.addEventListener('click', () => {
    const start = results.childElementCount;
    showBatch();
    results.children[start].firstElementChild.focus();
});
box.addEventListener('keydown', event => {
    if (event.isComposing) return;
    if (event.key === 'Escape') {
        input.value = '';
        render();
        input.focus();
        return;
    }
    if (event.key !== 'ArrowDown' && event.key !== 'ArrowUp') return;
    if (timer) render();
    const links = [input, ...results.querySelectorAll('a')];
    if (!more.hidden) links.push(more);
    const index = links.indexOf(document.activeElement);
    if (index === -1) return;
    event.preventDefault();
    const next = index + (event.key === 'ArrowDown' ? 1 : -1);
    links[Math.max(0, Math.min(next, links.length - 1))].focus();
});
loadIndex();
