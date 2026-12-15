import assert from 'node:assert/strict';
import { test } from 'node:test';

import { CameraRenderer } from './renderers/camera.js';
import { KvLatestRenderer } from './renderers/kv-latest.js';

function element() {
  return {
    children: [], parent: null, textContent: '', style: {},
    classList: { add() {}, remove() {} },
    appendChild(child) { this.children.push(child); child.parent = this; },
    remove() {
      if (this.parent) {
        this.parent.children.splice(this.parent.children.indexOf(this), 1);
        this.parent = null;
      }
    },
  };
}

function withLatest(run) {
  const original = Object.getOwnPropertyDescriptor(globalThis, 'document');
  const renderer = { ...KvLatestRenderer };
  const container = element();
  try {
    globalThis.document = { createElement: element };
    renderer.mount(container);
    const receive = payload => renderer.onData(new TextEncoder().encode(JSON.stringify(payload)));
    const cell = (...path) => renderer._cells[JSON.stringify(path)];
    run({ renderer, container, receive, cell });
  } finally {
    renderer.unmount();
    if (original) Object.defineProperty(globalThis, 'document', original);
    else delete globalThis.document;
  }
}

test('compressed PNG and JPEG streams select the camera renderer', () => {
  assert.equal(CameraRenderer.canRender('image/png'), true);
  assert.equal(CameraRenderer.canRender('image/jpeg'), true);
  assert.equal(CameraRenderer.canRender('image/depth-zlib'), false);
});

test('camera passes PNG and JPEG MIME types to the actual object URL Blob', () => {
  const originals = ['Blob', 'document'].map(key => [key, Object.getOwnPropertyDescriptor(globalThis, key)]);
  const create = Object.getOwnPropertyDescriptor(URL, 'createObjectURL');
  const revoke = Object.getOwnPropertyDescriptor(URL, 'revokeObjectURL');
  const blobs = [];
  const revoked = [];
  const renderer = { ...CameraRenderer };
  try {
    globalThis.document = { createElement: element };
    globalThis.Blob = class {
      constructor(parts, options) { this.parts = parts; this.type = options.type; }
    };
    URL.createObjectURL = blob => { blobs.push(blob); return `blob:test-${blobs.length}`; };
    URL.revokeObjectURL = url => revoked.push(url);
    renderer.mount(element());
    const bytes = new Uint8Array([1, 2, 3]);
    renderer.onData(bytes, 'image/png');
    renderer.onData(bytes, 'image/jpeg');
    assert.deepEqual(blobs.map(blob => blob.type), ['image/png', 'image/jpeg']);
    for (const blob of blobs) {
      assert.ok(blob instanceof Blob);
      assert.equal(blob.parts[0], bytes);
    }
    assert.deepEqual(revoked, ['blob:test-1']);
    renderer.unmount();
    assert.deepEqual(revoked, ['blob:test-1', 'blob:test-2']);
  } finally {
    renderer.unmount();
    Object.defineProperty(URL, 'createObjectURL', create);
    Object.defineProperty(URL, 'revokeObjectURL', revoke);
    for (const [key, descriptor] of originals) {
      if (descriptor) Object.defineProperty(globalThis, key, descriptor);
      else delete globalThis[key];
    }
  }
});

test('the latest panel removes children of replaced parents and retains unrelated fields', () => {
  withLatest(({ renderer, receive, cell }) => {
    receive({ measurement: { min: 2, max: 5 }, status: 'ready' });
    const oldMax = cell('measurement', 'max');
    receive({ measurement: { min: 3 } });
    assert.equal(oldMax.el.parent, null);
    assert.equal(cell('measurement', 'max'), undefined);
    assert.equal(cell('measurement', 'min').valueEl.textContent, '3');
    const oldMin = cell('measurement', 'min');
    receive({ measurement: null });
    assert.equal(oldMin.el.parent, null);
    assert.equal(cell('measurement', 'min'), undefined);
    assert.equal(cell('measurement').valueEl.textContent, '—');
    assert.equal(cell('status').valueEl.textContent, 'ready');
    assert.equal(renderer._el.children.length, 2);
  });
});

test('parent representation changes clear old scalar, array and empty-object cells', () => {
  withLatest(({ renderer, receive, cell }) => {
    receive({ status: 'ready' });
    for (const value of [null, 7, [1, 2], {}]) {
      receive({ measurement: value });
      const parent = cell('measurement');
      assert.ok(parent);
      assert.equal(parent.rootKey, 'measurement');
      receive({ measurement: '{"min":3}' });
      assert.equal(parent.el.parent, null);
      assert.equal(cell('measurement'), undefined);
      assert.equal(cell('measurement', 'min').valueEl.textContent, '3');
      assert.equal(renderer._el.children.length, 2);
      receive({ measurement: value });
      assert.equal(cell('measurement', 'min'), undefined);
      assert.ok(cell('measurement'));
      assert.equal(renderer._el.children.length, 2);
    }
    receive({ measurement: '{"max":5}' });
    receive({ status: 'done' });
    assert.equal(cell('measurement', 'max').valueEl.textContent, '5');
    assert.equal(cell('status').valueEl.textContent, 'done');
  });
});

test('a top-level dotted key survives updates to a different root', () => {
  withLatest(({ receive, cell }) => {
    receive({ 'a.b': 1 });
    receive({ a: { x: 2 } });
    assert.equal(cell('a.b').valueEl.textContent, '1');
    assert.equal(cell('a', 'x').valueEl.textContent, '2');
  });
});

for (const payload of [{ 'a.b': 1, a: { b: 2 } }, { a: { b: 2 }, 'a.b': 1 }]) {
  test(`dotted and nested paths stay independent in key order ${Object.keys(payload)}`, () => {
    withLatest(({ renderer, receive, cell }) => {
      receive(payload);
      assert.equal(Object.keys(renderer._cells).length, 2);
      assert.equal(renderer._el.children.length, 2);
      assert.equal(cell('a.b').valueEl.textContent, '1');
      assert.equal(cell('a', 'b').valueEl.textContent, '2');
      assert.equal(cell('a.b').keyEl.textContent, 'a.b');
      assert.equal(cell('a', 'b').keyEl.textContent, 'a.b');
      assert.equal(cell('a.b').rootKey, 'a.b');
      assert.equal(cell('a', 'b').rootKey, 'a');
      receive({ a: { x: 3 } });
      assert.equal(cell('a', 'b'), undefined);
      assert.equal(cell('a', 'x').valueEl.textContent, '3');
      assert.equal(cell('a.b').valueEl.textContent, '1');
      receive({ 'a.b': 9 });
      assert.equal(cell('a.b').valueEl.textContent, '9');
      assert.equal(cell('a', 'x').valueEl.textContent, '3');
      receive({ a: {} });
      assert.equal(cell('a', 'x'), undefined);
      assert.equal(cell('a').valueEl.textContent, '{}');
      assert.equal(cell('a.b').valueEl.textContent, '9');
      receive({ 'a.b': null });
      assert.equal(cell('a.b').valueEl.textContent, '—');
      assert.equal(cell('a').valueEl.textContent, '{}');
      assert.equal(renderer._el.children.length, 2);
    });
  });
}

test('unchanged values still refresh the cell source and label', () => {
  withLatest(({ renderer }) => {
    renderer._updateCell('cell', 1, 'old label', 'old root');
    const cell = renderer._cells.cell;
    renderer._updateCell('cell', 1, 'new label', 'new root');
    assert.equal(renderer._cells.cell, cell);
    assert.equal(cell.lastValue, '1');
    assert.equal(cell.rootKey, 'new root');
    assert.equal(cell.keyEl.textContent, 'new label');
  });
});

test('unmount and remount discard old state and DOM', () => {
  withLatest(({ renderer, container, receive, cell }) => {
    receive({ measurement: '{"min":3}', status: 'ready' });
    const oldPanel = renderer._el;
    renderer.unmount();
    assert.equal(oldPanel.parent, null);
    assert.equal(container.children.length, 0);
    assert.equal(renderer._el, null);
    assert.deepEqual(renderer._cells, {});
    renderer.mount(container);
    assert.notEqual(renderer._el, oldPanel);
    assert.equal(renderer._el.children.length, 0);
    receive({ fresh: 4 });
    assert.equal(cell('status'), undefined);
    assert.equal(cell('measurement', 'min'), undefined);
    assert.equal(cell('fresh').valueEl.textContent, '4');
    assert.equal(container.children.length, 1);
  });
});
