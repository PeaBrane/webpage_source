// PaperMod loads this override after Fuse and the search form.
const input = document.getElementById('searchInput');
const results = document.getElementById('searchResults');
const box = document.getElementById('searchbox');
const statusLine = document.getElementById('search-status');
const sections = { post: 'Project', comps: 'Music', poems: 'Poem', publications: 'Math Phys Corner', cv: 'CV' };
let engine;

function render() {
    const query = input.value.trim();
    results.replaceChildren();
    if (!engine) return;
    statusLine.textContent = '';
    if (!query) return;

    const matches = engine.search(query);
    statusLine.textContent = matches.length === 0 ? 'No results found.' :
        matches.length === 1 ? '1 result' : matches.length + ' results';
    for (const { item } of matches) {
        const row = document.createElement('li');
        const label = document.createElement('span');
        label.className = 'result-type';
        const url = new URL(item.permalink, document.baseURI);
        const section = url.pathname.split('/')[1];
        label.textContent = section === 'publications' && url.hash ? 'Paper · ' + item.summary :
            sections[section] || 'Page';
        const link = document.createElement('a');
        link.href = item.permalink;
        link.append(label, item.title);
        row.append(link);
        results.append(row);
    }
}

function loadIndex() {
    fetch('../index.json')
        .then(response => {
            if (!response.ok) throw new Error('Could not load the search index');
            return response.json();
        })
        .then(data => {
            engine = new Fuse(data, {
                threshold: 0.4,
                ignoreLocation: true,
                keys: ['title', 'permalink', 'summary', 'content']
            });
            render();
        })
        .catch(() => { statusLine.textContent = 'Search is unavailable. Reload the page to try again.'; });
}
input.addEventListener('input', render);
box.addEventListener('keydown', event => {
    if (event.key === 'Escape') {
        input.value = '';
        render();
        input.focus();
        return;
    }
    if (event.key !== 'ArrowDown' && event.key !== 'ArrowUp') return;
    const links = [input, ...results.querySelectorAll('a')];
    const index = links.indexOf(document.activeElement);
    if (index === -1) return;
    event.preventDefault();
    const next = index + (event.key === 'ArrowDown' ? 1 : -1);
    links[Math.max(0, Math.min(next, links.length - 1))].focus();
});
loadIndex();
