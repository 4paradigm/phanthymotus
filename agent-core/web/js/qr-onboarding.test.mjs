import assert from 'node:assert/strict';
import { test } from 'node:test';
import { openQQOnboarding } from './qq-onboarding.js';
import { openWecomOnboarding } from './wecom-onboarding.js';

function dom() {
  const elements = new Map();
  for (const name of ['[role=status]', 'img', '[data-retry]', '[data-close]']) {
    elements.set(name, { removeAttribute(key) { delete this[key]; } });
  }
  return { querySelector: name => elements.get(name) };
}

const flush = () => new Promise(resolve => setImmediate(resolve));
const platforms = [
  { name: 'qq', open: openQQOnboarding, startBody: undefined,
    failure: '无法完成 QQ 连接，请检查网络后重试。' },
  { name: 'wecom', open: (panel, close) => openWecomOnboarding(panel, 'wecom-test', close),
    startBody: { channel_id: 'wecom-test' },
    failure: '无法完成企业微信扫码授权，请查看日志或使用手动配置。' },
];

for (const platform of platforms) {
  test(`${platform.name}: retry starts a fresh session and pagehide cancels it once`, async t => {
    globalThis.window = new EventTarget();
    const requests = [];
    const timers = [];
    const cleared = [];
    const states = [
      { session_id: 'old', status: 'expired' },
      { session_id: 'old', status: 'cancelled' },
      { session_id: 'new', status: 'waiting', qr_data_url: 'data:image/svg+xml;base64,abc' },
      { session_id: 'new', status: 'cancelled' },
    ];
    t.mock.method(globalThis, 'setTimeout', callback => {
      timers.push(callback);
      return callback;
    });
    t.mock.method(globalThis, 'clearTimeout', timer => cleared.push(timer));
    t.mock.method(globalThis, 'fetch', async (url, options) => {
      requests.push({ url, ...options, body: options.body && JSON.parse(options.body) });
      return { ok: true, json: async () => states.shift() };
    });
    const panel = dom();
    let closes = 0;
    const close = platform.open(panel, () => { closes++; });
    await flush();
    assert.equal(panel.querySelector('[data-retry]').hidden, false);
    assert.equal(timers.length, 0);
    await panel.querySelector('[data-retry]').onclick();
    await flush();
    assert.equal(panel.querySelector('img').hidden, false);
    assert.equal(timers.length, 1);
    window.dispatchEvent(new Event('pagehide'));
    close();
    await flush();

    assert.equal(closes, 1);
    assert.deepEqual(cleared, [timers[0]]);
    assert.deepEqual(requests.map(value => value.url),
      ['start', 'cancel', 'start', 'cancel'].map(action => `/api/channel/${platform.name}/qr/${action}`));
    assert.deepEqual(requests.map(value => value.body), [
      platform.startBody, { session_id: 'old' }, platform.startBody, { session_id: 'new' },
    ]);
    assert.ok(requests.every(value => value.method === 'POST' && value.cache === 'no-store'));
    assert.deepEqual(requests.map(value => value.keepalive), [false, true, false, true]);
  });

  test(`${platform.name}: closing during start cancels the late session without polling`, async t => {
    globalThis.window = new EventTarget();
    const requests = [];
    let resolveStart;
    let polls = 0;
    t.mock.method(globalThis, 'setTimeout', () => { polls++; });
    t.mock.method(globalThis, 'clearTimeout', () => {});
    t.mock.method(globalThis, 'fetch', (url, options) => {
      requests.push({ url, body: options.body && JSON.parse(options.body) });
      return requests.length === 1 ? new Promise(resolve => { resolveStart = resolve; })
        : Promise.resolve({ ok: true, json: async () => ({ status: 'cancelled' }) });
    });
    const close = platform.open(dom(), () => {});
    close();
    resolveStart({ ok: true, json: async () => ({ session_id: 'late', status: 'waiting' }) });
    await flush();
    assert.deepEqual(requests, [
      { url: `/api/channel/${platform.name}/qr/start`, body: platform.startBody },
      { url: `/api/channel/${platform.name}/qr/cancel`, body: { session_id: 'late' } },
    ]);
    assert.equal(polls, 0);
  });

  for (const failure of [
    { status: 403, detail: 'private detail', expected: '请先启用 Dashboard 身份验证。' },
    { status: 400, detail: '该渠道 ID 已存在',
      expected: platform.name === 'wecom' ? '该渠道 ID 已存在' : platform.failure },
    { status: 502, invalidJSON: true, expected: platform.failure },
  ]) {
    test(`${platform.name}: preserves HTTP ${failure.status} error handling`, async t => {
      globalThis.window = new EventTarget();
      t.mock.method(globalThis, 'fetch', async () => ({
        ok: false, status: failure.status,
        json: async () => {
          if (failure.invalidJSON) throw new Error('invalid JSON');
          return { detail: failure.detail };
        },
      }));
      const panel = dom();
      const close = platform.open(panel, () => {});
      await flush();
      assert.equal(panel.querySelector('[role=status]').textContent, failure.expected);
      assert.equal(panel.querySelector('[data-retry]').hidden, false);
      close();
    });
  }
}
