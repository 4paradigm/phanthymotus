import assert from 'node:assert/strict';
import { test } from 'node:test';
import { MapRelocalization } from './renderers/map-relocalization.js';

function mapFrame(meta) {
  const payload = new TextEncoder().encode(JSON.stringify({ version: 3, map_points: 1, ...meta }));
  const view = new DataView(new ArrayBuffer(33 + payload.length));
  view.setUint8(12, 7);
  view.setUint32(13, 1, true);
  view.setUint32(29, payload.length, true);
  new Uint8Array(view.buffer, 33).set(payload);
  return view;
}

test('the picker closes when the preview changes to a map that cannot relocalize', () => {
  const picker = new MapRelocalization(null, 'helios');
  picker.open = { style: {} };
  let closed = false;
  picker.onFrame(mapFrame({ active_map: 'lab', relocalize: true }), 1);
  assert.equal(picker.frame.name, 'lab');
  picker.panel = { remove: () => { closed = true; } };
  picker.onFrame(mapFrame({ active_map: 'other', relocalize: false }), 1);
  assert.equal(picker.frame, null);
  assert.equal(picker.open.style.display, 'none');
  assert.equal(closed, true);
});

test('a picked pose goes to the map stream owner and requires a localization result', async t => {
  const picker = new MapRelocalization(null, 'helios:map');
  const pose = { x: 3, y: -2, yaw: Math.PI / 2 };
  const mock = t.mock.method(globalThis, 'fetch', async () => ({
    ok: true,
    json: async () => ({ code: 200, data: [{ text: JSON.stringify({ status: 'localized', map_name: 'lab' }) }] }),
  }));
  await picker.submit('lab', pose);
  const [url, options] = mock.mock.calls[0].arguments;
  assert.equal(url, '/api/mcp/helios%3Amap/call?timeout_s=20');
  assert.deepEqual(JSON.parse(options.body), {
    tool: 'controlled_spatial', arguments: { action: 'relocalize', map_name: 'lab', ...pose },
  });
  await assert.rejects(picker.submit('other', pose), /底盘未确认定位/);
});
