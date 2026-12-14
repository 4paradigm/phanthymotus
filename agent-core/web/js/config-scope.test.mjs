/** `scope: "tool"` — a setting the sidebar owns alone (config-scope.js). */
import { test } from 'node:test';
import assert from 'node:assert';
import { isToolScope, cardSharedKeys, sidebarKeys, mergeSharedRow } from './config-scope.js';

const VOP = {
  model: { scope: 'tool', default: 'yoloe-26s-seg' },
  confidence: { scope: 'instance', default: 0.3 },
};
const DEPTH = {
  backend: { scope: 'shared', default: 'yolo' },
  fps: { scope: 'instance', default: 2 },
};

test('a tool-scope field is never offered on a card', () => {
  assert.deepStrictEqual(cardSharedKeys(VOP), []);
  assert.deepStrictEqual(cardSharedKeys({ ...DEPTH, ...VOP }), ['backend']);
});

test('the sidebar keeps its tool-scope fields once the tool has cards', () => {
  assert.deepStrictEqual(sidebarKeys(VOP, false), ['model']);
  assert.deepStrictEqual(sidebarKeys(VOP, true), ['model']);
});

test('shared fields move to the card once there is one, as before', () => {
  assert.deepStrictEqual(sidebarKeys(DEPTH, false), ['backend']);
  assert.deepStrictEqual(sidebarKeys(DEPTH, true), []);
  assert.deepStrictEqual(sidebarKeys({ ...DEPTH, ...VOP }, true), ['model']);
});

test('a tool with only instance fields still shows them as defaults', () => {
  const props = { fps: { scope: 'instance' } };
  assert.deepStrictEqual(sidebarKeys(props, false), ['fps']);
});

test('saving one dialog keeps the keys the other one owns', () => {
  const saved = { model: 'ovdeim-m-768', backend: 'yolo' };
  // A card's dialog saves `backend` only; the sidebar's `model` survives.
  assert.deepStrictEqual(mergeSharedRow(saved, { backend: 'depthart' }, ['backend']),
                         { model: 'ovdeim-m-768', backend: 'depthart' });
  // A key the dialog showed and the user cleared is gone, not resurrected.
  assert.deepStrictEqual(mergeSharedRow(saved, {}, ['model']), { backend: 'yolo' });
  assert.deepStrictEqual(mergeSharedRow(undefined, { model: 'x' }, ['model']), { model: 'x' });
});

test('only an explicit "tool" counts', () => {
  assert.strictEqual(isToolScope({ scope: 'shared' }), false);
  assert.strictEqual(isToolScope({}), false);
  assert.strictEqual(isToolScope(undefined), false);
});

test('a card with no dialog of its own leaves the settings in the sidebar', () => {
  // asr: every key shared, none instance, so its card has no gear.
  const ASR = { asr_model: { scope: 'shared' }, vad_threshold: { scope: 'shared' } };
  assert.deepStrictEqual(sidebarKeys(ASR, true), ['asr_model', 'vad_threshold']);
  assert.deepStrictEqual(sidebarKeys(ASR, false), ['asr_model', 'vad_threshold']);
});
