// Run after a production build, optionally passing its destination directory.
import assert from 'node:assert/strict';
import { readFileSync, statSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import './check-publications.mjs';

const root = fileURLToPath(new URL('../', import.meta.url));
const build = resolve(root, process.argv[2] ?? 'public');
const read = file => readFileSync(join(build, file), 'utf8');
const index = JSON.parse(read('index.json'));
const origin = 'https://peabrane.github.io';

assert.doesNotMatch(read('index.html'), /livereload\.js|localhost:1313/);
assert(index.every(item => new URL(item.permalink).origin === origin), 'Unexpected search origin');
const compositions = [...read('tags/composition/index.html').matchAll(/href="?([/]comps[/][^" >]+[/])/g)];
assert(compositions.length, 'No recordings in the composition topic');
for (const [, url] of compositions) {
    const entry = index.find(item => item.permalink === origin + url);
    assert(entry?.tags.includes('Composition'), 'Missing search topic for ' + url);
}

assert(index.some(item => item.permalink === origin + '/cv/'), 'CV missing from search');
assert(read('sitemap.xml').includes('<loc>' + origin + '/cv/</loc>'), 'CV missing from sitemap');
assert.doesNotMatch(read('index.xml'), /<pubDate>[^<]* 0001 |<link>[^<]*\/cv\/<\/link>/);
assert.doesNotMatch(read('cv/index.html'), /0001-01-01|BlogPosting/);
const cv = readFileSync(join(root, 'static/cv/pei_cv.pdf'));
for (const url of ['cv/pei_cv.pdf', 'pei_cv.pdf']) {
    assert(cv.equals(readFileSync(join(build, url))), 'Stale CV at /' + url);
}

const photo = readFileSync(join(build, 'img/poems/leaves.jpg'));
assert(!photo.includes('Exif\0\0'), 'Remove photo metadata before publication');
for (const page of ['poems/leaf', 'post/dynosim']) {
    const html = read(page + '/index.html');
    const sets = [...html.matchAll(/<source [^>]*srcset="([^"]+)"/g)];
    assert(sets.length, 'Missing responsive images on ' + page);
    for (const [, sources] of sets) {
        const previews = sources.split(',');
        assert(previews.length > 1, 'Missing preview sizes on ' + page);
        for (const candidate of previews) {
            const [url] = candidate.trim().split(/\s+/);
            assert(statSync(join(build, url)).size, 'Empty preview ' + url);
        }
    }
}
console.log('Production URLs, CV, feeds and image assets verified');
