import assert from 'node:assert/strict';
import { test } from 'node:test';
import { deflateSync } from 'node:zlib';
import { DepthZlibRenderer } from './renderers/camera.js';

function depthFrame(width, height, millimetres) {
  const raw = new Uint16Array(width * height).fill(millimetres);
  return Uint8Array.from(deflateSync(new Uint8Array(raw.buffer))).buffer;
}

function mountedRenderer(t) {
  const drawn = [];
  const context = {
    createImageData(width, height) {
      return { width, height, data: new Uint8ClampedArray(width * height * 4) };
    },
    putImageData(image) {
      drawn.push([image.width, image.height]);
    },
  };
  const element = () => ({
    style: {},
    appendChild() {},
    remove() {},
    getContext() { return context; },
  });
  globalThis.document = { createElement: element };
  t.after(() => { delete globalThis.document; });
  const container = element();
  const renderer = { ...DepthZlibRenderer };
  renderer.mount(container);
  return { drawn, renderer, container };
}

test('slow depth rendering keeps the newest pending frame', async (t) => {
  const { drawn, renderer } = mountedRenderer(t);
  const full = depthFrame(640, 480, 700);
  const old = depthFrame(640, 480, 1250);
  const compact = depthFrame(256, 192, 1800);
  const first = renderer.onData(full);
  await renderer.onData(old);
  await renderer.onData(compact);
  await first;

  assert.deepEqual(drawn, [[640, 480], [256, 192]]);
});

test('an already decoding frame cannot draw after the depth panel remounts', async (t) => {
  const { drawn, renderer, container } = mountedRenderer(t);
  const first = renderer.onData(depthFrame(640, 480, 700));
  renderer.unmount();
  renderer.mount(container);
  await renderer.onData(depthFrame(256, 192, 1800));
  await first;

  assert.deepEqual(drawn, [[256, 192]]);
});
