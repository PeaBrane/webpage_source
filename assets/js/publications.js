(() => {
    const field = document.getElementById('paper-query');
    if (!field) return;
    const count = document.getElementById('paper-count');
    const empty = document.getElementById('no-papers');
    const fold = text => text.normalize('NFKD').toLowerCase().replace(/\p{M}/gu, '')
        .replace(/[^\p{L}\p{N}]+/gu, ' ').trim();
    const groups = Array.from(document.querySelectorAll('.paper-group'), section => {
        const name = section.querySelector('h2').textContent;
        const link = document.querySelector('.subjects a[href="#' + section.id + '"]');
        const entries = Array.from(section.querySelectorAll('.paper'), row => ({
            row,
            terms: fold([row.textContent, row.dataset.terms, name, row.id].join(' '))
        }));
        return { section, link, entries };
    });
    function filter() {
        const query = field.value.trim().replace(/^(?:https?:\/\/(?:dx\.)?doi\.org\/|doi:\s*)/i, '');
        const terms = fold(query).split(' ');
        let hits = 0, subjects = 0;
        for (const { section, link, entries } of groups) {
            let n = 0;
            for (const { row, terms: index } of entries) {
                row.hidden = !terms.every(word => index.includes(word));
                if (!row.hidden) n++;
            }
            link.querySelector('.subject-count').textContent = n;
            section.hidden = link.hidden = !n;
            hits += n;
            if (n) subjects++;
        }
        count.textContent = hits + (hits === 1 ? ' paper' : ' papers') +
            ' in ' + subjects + (subjects === 1 ? ' subject' : ' subjects');
        empty.hidden = hits !== 0;
    }
    function reset() {
        field.value = '';
        filter();
    }
    function revealAnchor() {
        const target = document.getElementById(location.hash.slice(1));
        if (target && target.closest('[hidden]')) {
            reset();
            target.scrollIntoView();
        }
    }
    document.getElementById('papers-filter').hidden = false;
    field.addEventListener('input', filter);
    // PaperMod scrolls on click and uses pushState, which doesn't fire hashchange.
    document.getElementById('paper-list').addEventListener('click', event => {
        const link = event.target.closest('a[data-related]');
        if (link && document.getElementById(link.hash.slice(1))?.closest('[hidden]')) reset();
    }, true);
    empty.querySelector('button').addEventListener('click', () => { reset(); field.focus(); });
    window.addEventListener('hashchange', revealAnchor);
    window.addEventListener('pageshow', () => { filter(); revealAnchor(); });
    filter();
    revealAnchor();
})();
