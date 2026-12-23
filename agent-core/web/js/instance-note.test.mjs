/** The note above a card's instance-config fields (instance-note.js). */
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { instanceDialogNote } from './instance-note.js';

const REMOTE_MIC = { properties: { device_id: {
  type: 'string', format: 'audio-input-device', scope: 'instance' } } };
const REMOTE_CAMERA = { properties: { device_id: {
  type: 'string', format: 'video-input-device', scope: 'instance' } } };
const VOP = { properties: { confidence: { type: 'number', scope: 'instance' } } };

test('a device-picker dialog shows no fixed note above the picker', () => {
  assert.equal(instanceDialogNote('浏览器麦克风 — 采集本地麦克风', REMOTE_MIC), null);
  assert.equal(instanceDialogNote('Remote camera', REMOTE_CAMERA), null);
});

test('any other dialog keeps the tool description', () => {
  assert.equal(instanceDialogNote('frozen classes', VOP), 'frozen classes');
});

test('no description, no note', () => {
  assert.equal(instanceDialogNote(undefined, VOP), null);
  assert.equal(instanceDialogNote('', null), null);
});
