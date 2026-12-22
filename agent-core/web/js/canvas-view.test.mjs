import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { runInNewContext } from 'node:vm';

// The view (zoom/pan) is per browser, the card positions are shared. After a
// colleague lays out the canvas from another machine, this browser's remembered
// view can frame none of the cards: the layout loads, the start dialog lists
// every card, and the canvas is blank. These exercise the real helpers that
// bring the cards back on screen in that case — and only in that case.
const source = readFileSync(new URL('./canvas.js', import.meta.url), 'utf8').replace(/\r\n/g, '\n');
function code(name) {
  const at = source.search(new RegExp(`(?:async )?function ${name}\\(`));
  assert.ok(at >= 0, `missing canvas function: ${name}`);
  return source.slice(at, source.indexOf('\n}\n', at) + 3);
}
const helpers = ['_applyTransform', '_fitToViewport', '_anyCardInView', '_ensureCardsInView',
  '_canvasVisible'].map(code).join('\n');

function fixture({ cards = [], zoom = 1, tx = 0, ty = 0, visible = true, width = 1000, height = 600 } = {}) {
  const saved = [];
  const ctx = {
    _cards: cards.map(c => ({ ...c, el: { offsetWidth: 260, offsetHeight: 160 } })),
    _zoom: zoom, _tx: tx, _ty: ty,
    ZOOM_MIN: 0.25, ZOOM_MAX: 2.5, CARD_W: 260, CARD_H: 140,
    _canvasEl: { getBoundingClientRect: () => ({ width, height }) },
    _viewport: { style: {}, offsetParent: visible ? {} : null },
    _zoomLabel: null,
    _fitPending: false,
    _saveViewport: () => saved.push({ zoom: ctx._zoom, tx: ctx._tx, ty: ctx._ty }),
    window: { innerWidth: width },
    Math,
  };
  const api = runInNewContext(`${helpers}\n({ _anyCardInView, _ensureCardsInView })`, ctx);
  return { ctx, api, saved };
}

test('a view that frames at least one card is left alone', () => {
  const f = fixture({ cards: [{ id: 'a', x: 100, y: 100 }, { id: 'b', x: 5000, y: 5000 }] });
  assert.equal(f.api._anyCardInView(), true);
  assert.equal(f.api._ensureCardsInView(), false);
  assert.deepEqual([f.ctx._zoom, f.ctx._tx, f.ctx._ty], [1, 0, 0]);
  assert.equal(f.saved.length, 0);
});

test('a card partly off the edge still counts as in view', () => {
  // Card at world (-200, -100) with a 260x160 box: its bottom-right corner shows.
  const f = fixture({ cards: [{ id: 'a', x: -200, y: -100 }] });
  assert.equal(f.api._anyCardInView(), true);
});

test('cards placed from another browser, all off screen, are fitted into view', () => {
  const f = fixture({ cards: [{ id: 'a', x: 3000, y: 2000 }, { id: 'b', x: 3300, y: 2000 }],
                      zoom: 1.5, tx: 40, ty: 40 });
  assert.equal(f.api._anyCardInView(), false);
  assert.equal(f.api._ensureCardsInView(), true);
  assert.equal(f.api._anyCardInView(), true);
  // Remembered, so the next load restores this instead of re-fitting.
  assert.equal(f.saved.length, 1);
  assert.deepEqual(f.saved[0], { zoom: f.ctx._zoom, tx: f.ctx._tx, ty: f.ctx._ty });
  assert.match(f.ctx._viewport.style.transform, /translate\(.*\) scale\(/);
});

test('an off-screen view counts the zoom, not just the pan', () => {
  // At zoom 2.5 a card at (500, 300) lands at (1250, 750) on a 1000x600 canvas.
  const f = fixture({ cards: [{ id: 'a', x: 500, y: 300 }], zoom: 2.5 });
  assert.equal(f.api._anyCardInView(), false);
  assert.equal(f.api._ensureCardsInView(), true);
});

test('an empty canvas is never moved', () => {
  const f = fixture({ zoom: 0.5, tx: -900, ty: -900 });
  assert.equal(f.api._ensureCardsInView(), false);
  assert.deepEqual([f.ctx._zoom, f.ctx._tx, f.ctx._ty], [0.5, -900, -900]);
});

test('a hidden canvas defers the check until it is laid out again', () => {
  const f = fixture({ cards: [{ id: 'a', x: 3000, y: 2000 }], visible: false });
  assert.equal(f.api._ensureCardsInView(), false);
  assert.equal(f.ctx._fitPending, true);
  assert.deepEqual([f.ctx._zoom, f.ctx._tx, f.ctx._ty], [1, 0, 0]);
  // Canvas comes back (monitor mode left): the deferred fit runs.
  f.ctx._viewport.offsetParent = {};
  assert.equal(f.api._ensureCardsInView(), true);
  assert.equal(f.ctx._fitPending, false);
  assert.equal(f.api._anyCardInView(), true);
});
