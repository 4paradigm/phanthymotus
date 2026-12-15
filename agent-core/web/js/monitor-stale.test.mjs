import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { runInNewContext } from 'node:vm';

const source = readFileSync(new URL('./monitor-dashboard.js', import.meta.url), 'utf8');

function fixture() {
  const cards = new Map(), timers = new Map();
  let next = 0;
  const ctx = {
    _cards: cards, ArrayBuffer,
    setTimeout(fn) { timers.set(++next, fn); return next; },
    clearTimeout(id) { timers.delete(id); },
    _handleWsMessage: () => true,
  };
  const code = source.slice(source.indexOf('function _wsHandler('), source.indexOf('function _refreshRenderer('));
  const handler = runInNewContext(code + ';_wsHandler', ctx);

  function card(key) {
    const status = { hidden: true };
    const classes = new Set();
    let pending;
    const c = {
      ws: {}, format: 'image/jpeg',
      el: {
        classList: { add: name => classes.add(name), remove: (...names) => names.forEach(name => classes.delete(name)) },
        querySelector: () => status,
      },
      renderer: {
        onData(data, format, ready) {
          if (data.byteLength === 2) pending = () => {
            if (!ready()) return false;
            this.frame = data;
            return true;
          };
        },
      },
    };
    cards.set(key, c);
    const handle = handler(key, () => c.renderer, c.format, c.ws);
    function send(data = new ArrayBuffer(2)) {
      handle({ data });
      const complete = pending;
      pending = undefined;
      return complete;
    }
    function loadFrame() {
      const complete = send();
      assert.equal(complete(), true);
    }
    return { c, status, classes, send, loadFrame };
  }
  return { cards, timers, card, ctx };
}

test('no timer before first valid frame; nonframes and bad images ignored', () => {
  const f = fixture(), a = f.card('/a');
  for (const data of ['{"type":"ping"}', '{"type":"meta"}', '{"type":"error"}', new ArrayBuffer(0), new ArrayBuffer(1)]) {
    assert.equal(a.send(data), undefined);
  }
  assert.equal(f.timers.size, 0);
  assert.equal(a.c.gotData, undefined);
});

test('cards expire independently; valid recovery only resets its own notice', () => {
  const f = fixture(), a = f.card('/a'), b = f.card('/b');
  a.loadFrame();
  b.loadFrame();
  for (const callback of f.timers.values()) callback();
  assert.equal(a.status.hidden, false);
  assert.equal(b.status.hidden, false);
  a.loadFrame();
  assert.equal(a.status.hidden, true);
  assert.equal(b.status.hidden, false);
});

test('old socket cannot update replacement card', () => {
  const f = fixture(), a = f.card('/a'), replacement = f.card('/a');
  assert.equal(a.send(), undefined);
  assert.equal(replacement.c.gotData, undefined);
  assert.equal(f.timers.size, 0);
});

test('valid JPEG resize saves layout and preserves the last frame and stale notice', () => {
  const f = fixture(), a = f.card('/a');
  const card = a.c;
  const frame = new ArrayBuffer(2);
  const complete = a.send(frame);
  assert.equal(complete(), true);
  const { staleTimer } = card;
  const expire = f.timers.get(staleTimer);
  expire();
  assert.equal(a.status.hidden, false);
  const { renderer } = card;
  const start = source.indexOf('function _onPointerEnd(');
  const end = source.slice(start, source.indexOf('\n}', start) + 2);
  const save = source.slice(source.indexOf('function _saveLayout('), source.indexOf('function _loadLayout('));
  let saved;
  Object.assign(card, { col: 1, row: 1, colSpan: 3, rowSpan: 2 });
  runInNewContext(end + save + ';_onPointerEnd()', {
    ...f.ctx,
    _drag: { card, topicPath: '/a', kind: 'resize', moved: true, valid: true },
    _edgeTimer: null, _hideGridOverlay() {}, _onPointerMove() {}, _blockTouchScroll() {},
    document: { removeEventListener() {} },
    _refreshRenderer() { assert.fail('JPEG renderer rebuilt'); },
    STORAGE_KEY: 'layout',
    localStorage: { setItem(key, value) { saved = JSON.parse(value); } },
  });
  assert.deepEqual(saved['/a'], { col: 1, row: 1, colSpan: 3, rowSpan: 2 });
  assert.equal(card.renderer, renderer);
  assert.equal(renderer.frame, frame);
  assert.equal(card.gotData, true);
  assert.ok(a.classes.has('has-data'));
  assert.equal(a.status.hidden, false);
  assert.equal(card.staleTimer, staleTimer);
  assert.equal(f.timers.get(staleTimer), expire);
  assert.equal(f.timers.size, 1);
});

test('in-flight decode cannot update a removed card', () => {
  const f = fixture(), a = f.card('/a');
  const complete = a.send();
  f.cards.clear();
  assert.equal(complete(), false);
  assert.equal(f.timers.size, 0);
  assert.equal(a.c.gotData, undefined);
});

test('renderer rebuild invalidates in-flight decode', () => {
  const f = fixture(), a = f.card('/a');
  const complete = a.send();
  a.c.generation = 1;
  assert.equal(complete(), false);
  assert.equal(f.timers.size, 0);
  assert.equal(a.c.gotData, undefined);
});
