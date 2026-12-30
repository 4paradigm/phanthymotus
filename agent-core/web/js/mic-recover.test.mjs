/**
 * A browser microphone that stops delivering sound must come back by itself.
 *
 * On a front-desk U1 Pro the laptop's microphone went quiet for five hours: the
 * page still said it was recording, the robot heard nobody, and only
 * restarting the canvas brought it back. mic-stream.js handled none of the ways
 * a running capture ends (device lost or muted, graph suspended, socket closed,
 * frames that are all zero). These tests pin each of them, and the ways that
 * recovering could itself do harm: reopening after a stop, opening two
 * streams, switching to another microphone, or cutting a quiet room short.
 *
 * Run: node --test "agent-core/web/js/*.test.mjs"
 */
import { test, beforeEach, afterEach } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';

import { MIC_LIMITS, MIC_REASONS, diagnoseMic, isAllZero } from './mic-watch.js';

const media = { calls: [], fail: null, tracks: [], muted: false };

class FakeTrack {
  constructor() {
    this.label = 'Mic'; this.readyState = 'live'; this.muted = media.muted;
    this.stopped = false; this.listeners = {};
  }
  addEventListener(type, fn) { (this.listeners[type] ??= []).push(fn); }
  emit(type) { for (const fn of this.listeners[type] || []) fn(); }
  stop() { this.stopped = true; }
}
class FakeWebSocket {
  static OPEN = 1;
  static all = [];
  static refuse = false;
  constructor() {
    this.readyState = 0; this.sent = [];
    FakeWebSocket.all.push(this);
    queueMicrotask(() => {
      if (FakeWebSocket.refuse) { this.readyState = 3; this.onerror && this.onerror(); return; }
      this.readyState = 1; this.onopen && this.onopen();
    });
  }
  send(data) { this.sent.push(data); }
  close() { this.readyState = 3; }
  drop() { this.readyState = 3; this.onclose && this.onclose(); }
}
class FakeAudioContext {
  static all = [];
  static startState = 'running';
  constructor() {
    this.sampleRate = 16000; this.state = FakeAudioContext.startState; this.resumes = 0;
    FakeAudioContext.all.push(this);
  }
  resume() { this.resumes++; return Promise.resolve(); }
  createMediaStreamSource() { return { connect() {} }; }
  createScriptProcessor() { this.processor = { connect() {}, disconnect() {} }; return this.processor; }
  createGain() { return { gain: {}, connect() {} }; }
  get destination() { return {}; }
  close() { this.state = 'closed'; return Promise.resolve(); }
}
Object.defineProperty(globalThis, 'navigator', {
  configurable: true,
  value: { mediaDevices: { async getUserMedia(constraints) {
    media.calls.push(constraints);
    if (media.fail) throw media.fail;
    const track = new FakeTrack();
    media.tracks.push(track);
    return { getTracks: () => [track], getAudioTracks: () => [track] };
  } } },
});
globalThis.WebSocket = FakeWebSocket;
globalThis.AudioContext = FakeAudioContext;
globalThis.localStorage = { getItem: () => null };
globalThis.location = { search: '' };
globalThis.document = { addEventListener() {} };
console.warn = () => {}; console.info = () => {}; console.error = () => {};

const mic = await import('./mic-stream.js');
const normalRetry = [...MIC_LIMITS.retryMs];
const flush = async () => { for (let i = 0; i < 5; i++) await new Promise((r) => setTimeout(r, 0)); };

let health, states, clock;
const realNow = Date.now;
const pass = (ms) => { clock += ms; };
const frame = (value = 0.2) => FakeAudioContext.all.at(-1).processor.onaudioprocess(
  { inputBuffer: { getChannelData: () => new Float32Array(256).fill(value) } });
/** Time passes with frames still arriving. */
const run = (ms, value) => { for (let t = 0; t < ms; t += 1000) { pass(1000); frame(value); mic.checkMic(); } };
const start = (options = async () => ({})) =>
  mic.startMicStream('wss://h/ws/mic', (s) => states.push(s), options, (h) => health.push(h));
const report = () => JSON.parse(FakeWebSocket.all.at(-1).sent[0]);

beforeEach(() => {
  mic.stopMicStream();
  media.calls.length = 0; media.tracks.length = 0; media.fail = null; media.muted = false;
  FakeWebSocket.all.length = 0; FakeWebSocket.refuse = false;
  FakeAudioContext.all.length = 0; FakeAudioContext.startState = 'running';
  MIC_LIMITS.retryMs = [0];
  health = []; states = []; clock = realNow(); Date.now = () => clock;
});
afterEach(() => { mic.stopMicStream(); Date.now = realNow; MIC_LIMITS.retryMs = [...normalRetry]; });

async function expectReopened(reason) {
  await flush();
  assert.equal(media.calls.length, 2, 'reopened exactly once');
  assert.equal(media.tracks[0].stopped, true, 'the old track is released');
  assert.equal(mic.isMicActive(), true);
  assert.equal(report().reason, reason);
  assert.equal(health[0].state, 'recovering');
  frame();
  assert.equal(health.at(-1).state, 'ok');
  assert.equal(health.at(-1).reason, reason);
}

test('an unplugged microphone is reopened', async () => {
  await start(); frame();
  media.tracks[0].readyState = 'ended';
  media.tracks[0].emit('ended');
  await expectReopened('device_lost');
});

test('a dropped connection is reopened', async () => {
  await start(); frame();
  FakeWebSocket.all[0].drop();
  await expectReopened('socket_closed');
});

test('a capture that stops producing frames is reopened, with the outage length', async () => {
  await start(); frame();
  pass(MIC_LIMITS.stallMs - 1); mic.checkMic();
  assert.equal(media.calls.length, 1, 'not before the limit');
  pass(1); mic.checkMic();
  await expectReopened('capture_stalled');
  assert.equal(report().down_ms, MIC_LIMITS.stallMs);
});

test('a graph suspended while running is resumed first, then reopened', async () => {
  await start(); frame();
  const ctx = FakeAudioContext.all[0];
  ctx.state = 'suspended';
  mic.checkMic();
  assert.equal(ctx.resumes, 1);
  assert.equal(media.calls.length, 1);
  pass(MIC_LIMITS.stallMs); mic.checkMic();
  await expectReopened('audio_suspended');
});

test('a system mute is given time to end, then reopened', async () => {
  await start(); frame();
  media.tracks[0].emit('mute');
  run(3000, 0); media.tracks[0].emit('unmute'); run(10000);
  assert.equal(media.calls.length, 1, 'a short mute is left alone');
  media.tracks[0].emit('mute');
  run(MIC_LIMITS.muteMs, 0);
  await expectReopened('device_muted');
});

test('a quiet room is not an outage, and neither is a short run of zeros', async () => {
  await start();
  run(600000, 1 / 32768);                    // the faintest non-zero sample
  run(MIC_LIMITS.zeroMs - 5000, 0); run(1000);
  assert.equal(media.calls.length, 1);
  assert.deepEqual(health, []);
});

test('endless zeros are reopened, less and less often while that does not help', async () => {
  await start(); frame();
  const gaps = [];
  let seen = media.calls.length, last = clock;
  for (let i = 0; i < 1300; i++) {
    run(1000, 0); await Promise.resolve();
    if (!mic.isMicActive()) await flush();
    if (media.calls.length !== seen) { seen = media.calls.length; gaps.push(clock - last); last = clock; }
  }
  assert.ok(gaps.length >= 3, `gaps ${gaps}`);
  for (let i = 1; i < gaps.length; i++) assert.ok(gaps[i] >= gaps[i - 1] * 1.8, `gaps ${gaps}`);
  assert.equal(health.filter((h) => h.state === 'recovering').length, 1, 'one outage, said once');
  assert.equal(health.filter((h) => h.state === 'failing').length, 1);
  assert.equal(health.some((h) => h.state === 'ok'), false, 'reopened is not recovered');
  frame();
  assert.equal(health.at(-1).state, 'ok');
});

test('a chosen microphone that is gone is waited for, never replaced', async () => {
  await start(async () => ({ deviceId: 'usb-mic' })); frame();
  media.fail = Object.assign(new Error('gone'), { name: 'OverconstrainedError' });
  MIC_LIMITS.retryMs = [0, 5];
  media.tracks[0].readyState = 'ended'; media.tracks[0].emit('ended');
  await flush();
  pass(MIC_LIMITS.announceMs); mic.checkMic();
  const failing = health.at(-1);
  assert.equal(failing.state, 'failing');
  assert.equal(failing.error.name, 'OverconstrainedError');
  media.fail = null;                          // plugged back in
  await new Promise((r) => setTimeout(r, 30));
  assert.equal(mic.isMicActive(), true);
  assert.ok(media.calls.every((c) => c.audio.deviceId.exact === 'usb-mic'));
  frame();
  assert.equal(health.at(-1).state, 'ok');
});

test('a stop during recovery ends it', async () => {
  await start(); frame();
  MIC_LIMITS.retryMs = [20];
  FakeWebSocket.all[0].drop();
  mic.stopMicStream();
  await new Promise((r) => setTimeout(r, 50));
  assert.equal(media.calls.length, 1, 'nothing is reopened after the stop');
  assert.equal(mic.isMicActive(), false);
});

test('a normal stop is not mistaken for an outage', async () => {
  await start(); frame();
  const ws = FakeWebSocket.all[0];
  mic.stopMicStream();
  ws.drop();
  pass(600000); mic.checkMic(); await flush();
  assert.equal(media.calls.length, 1);
  assert.deepEqual(health, []);
});

test('a start during recovery retries at once instead of opening a second stream', async () => {
  // The robot restarts: the socket drops, and its project_state event then
  // calls start while the page is between two attempts.
  await start(); frame();
  MIC_LIMITS.retryMs = [0, 60000];
  FakeWebSocket.refuse = true;
  FakeWebSocket.all[0].drop();
  await flush();
  assert.equal(media.calls.length, 2, 'the first attempt was refused');
  FakeWebSocket.refuse = false;
  assert.equal(await start(), true);
  assert.equal(media.calls.length, 3);
  assert.equal(FakeWebSocket.all.filter((w) => w.readyState === 1).length, 1);
});

test('waiting for the first click is reported, not retried', async () => {
  FakeAudioContext.startState = 'suspended';
  await start();
  pass(60000); mic.checkMic(); mic.checkMic();
  assert.equal(media.calls.length, 1);
  assert.deepEqual(health, [{ state: 'blocked' }]);
  FakeAudioContext.all[0].state = 'running';   // clicked, first frame not here yet
  mic.checkMic();
  assert.equal(media.calls.length, 1, 'the wait does not count as a stall');
  frame();
  assert.equal(health.at(-1).state, 'ok');
});

test('reopened but waiting for a click: the click is what the operator is told', async () => {
  await start(); frame();
  FakeAudioContext.startState = 'suspended';
  FakeWebSocket.all[0].drop();
  await flush();
  mic.checkMic();
  pass(60000); mic.checkMic(); mic.checkMic();
  assert.equal(media.calls.length, 2);
  assert.deepEqual(health.map((h) => h.state), ['recovering', 'blocked']);
});

test('an error from an earlier attempt is not shown once the device is open again', async () => {
  await start(); frame();
  MIC_LIMITS.retryMs = [0, 5];
  media.fail = Object.assign(new Error('busy'), { name: 'NotReadableError' });
  FakeWebSocket.all[0].drop();
  await flush();
  media.fail = null;
  await new Promise((r) => setTimeout(r, 30));
  pass(1000); frame(0); pass(MIC_LIMITS.announceMs); frame(0); mic.checkMic();
  assert.equal(health.at(-1).state, 'failing');
  assert.equal(health.at(-1).error, null);
});

test('a first start that fails still fails loudly and is not retried', async () => {
  media.fail = Object.assign(new Error('no'), { name: 'NotAllowedError' });
  await assert.rejects(start(), /no/);
  pass(60000); mic.checkMic(); await flush();
  assert.equal(media.calls.length, 1);
});

test('the diagnosis helpers', () => {
  assert.equal(isAllZero(new Int16Array(8)), true);
  assert.equal(isAllZero(Int16Array.of(0, 0, 1)), false);
  assert.equal(diagnoseMic({ now: 10, socketOpen: true, trackEnded: false, mutedAt: null,
    contextState: 'running', everRan: true, lastFrameAt: 5, zeroAt: null, zeroLimitMs: 60000 }), null);
});

test('the server knows every reason the page can report', () => {
  const py = readFileSync(new URL('../../src/browser_mic.py', import.meta.url), 'utf8');
  for (const [code, text] of Object.entries(MIC_REASONS)) {
    assert.ok(py.includes(`'${code}': '${text}'`), code);
  }
});

test('the canvas shows a lasting outage on the card and clears it', () => {
  const canvas = readFileSync(new URL('./canvas.js', import.meta.url), 'utf8');
  assert.match(canvas, /\(health\) => _onMicHealth\(card, health, deviceId\)/);
  assert.match(canvas, /_setMicAlert\(card, ''\)/);
});
