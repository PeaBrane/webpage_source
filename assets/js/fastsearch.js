// PaperMod loads this override after Fuse and the search form.
const input = document.getElementById('searchInput');
const results = document.getElementById('searchResults');
const box = document.getElementById('searchbox');
let engine;

function render() {
    const query = input.value.trim();
    results.replaceChildren();
    if (!engine || !query) return;

    const matches = engine.search(query);
    for (const { item } of matches) {
        const row = document.createElement('li');
        row.className = 'post-entry';
        const title = document.createElement('header');
        title.className = 'entry-header';
        const inLibrary = item.permalink.includes('/publications/#');
        title.textContent = item.title + (inLibrary ? ' · Paper' : '') + ' »';
        const link = document.createElement('a');
        link.href = item.permalink;
        link.setAttribute('aria-label', title.textContent);
        row.append(title, link);
        results.append(row);
    }
    if (!matches.length) results.textContent = 'No results found.';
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
        .catch(() => { results.textContent = 'Search is unavailable. Reload the page to try again.'; });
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
results.addEventListener('focusin', event => event.target.closest('li')?.classList.add('focus'));
results.addEventListener('focusout', event => event.target.closest('li')?.classList.remove('focus'));
loadIndex();
