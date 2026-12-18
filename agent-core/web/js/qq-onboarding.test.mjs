import assert from 'node:assert/strict';
import { test } from 'node:test';
import { readFile } from 'node:fs/promises';
import { openQQOnboarding } from './qr-onboarding.js';
import { openWecomOnboarding } from './wecom-onboarding.js';

const openers = { qq: openQQOnboarding,
  wecom: (panel, close) => openWecomOnboarding(panel, 'test', close) };

function dom() {
  const elements = new Map();
  for (const id of ['[role=status]', 'img', '[data-retry]', '[data-close]']) {
    elements.set(id, { removeAttribute(name) { delete this[name]; } });
  }
  return { querySelector: name => elements.get(name) };
}

const flush = () => new Promise(resolve => setImmediate(resolve));

async function polling(t, platform = 'qq', terminal = 'connected') {
  const panel = dom();
  const calls = [];
  const clock = [];
  const states = platform === 'qq' ? [
    { status: 'waiting', qr_data_url: 'data:image/svg+xml;base64,abc' },
    { status: 'gateway_pending', channel_id: 'qq_test' },
    { status: 'canvas_pending', channel_id: 'qq_test' },
    { status: 'connected', channel_id: 'qq_test' },
    { status: 'connected', channel_id: 'qq_test' },
  ] : [{ status: 'waiting', qr_data_url: 'data:image/svg+xml;base64,abc' },
    { status: 'connecting' }, { status: terminal, channel_id: 'test' }];
  t.mock.method(globalThis, 'fetch', async url => {
    calls.push(url.split('/').at(-1));
    return { ok: true, json: async () => ({ session_id: 'id', ...states.shift() }) };
  });
  globalThis.window = new EventTarget();
  t.mock.method(globalThis, 'setTimeout', func => clock.push(func));
  t.mock.method(globalThis, 'clearTimeout', () => {});
  let closed = false;
  const close = openers[platform](panel, () => { closed = true; });
  await flush();
  assert.equal(panel.querySelector('img').hidden, false);
  assert.match(panel.querySelector('[role=status]').textContent, /请使用.*扫码/);
  const endings = { connected: '企业微信已连接', saved: '已保存', duplicate: '该机器人已配置', id_conflict: '渠道 ID 已被使用' };
  for (const expected of platform === 'qq' ? ['正在连接 QQ Gateway', '开启智能控制', '消息输入已就绪']
    : ['正在连接企业微信', endings[terminal]]) {
    clock.shift()();
    await flush();
    assert.match(panel.querySelector('[role=status]').textContent, new RegExp(expected));
    assert.equal(panel.querySelector('img').hidden, true);
  }
  assert.equal(clock.length, 0);
  close();
  assert.equal(closed, true);
  assert.deepEqual(calls, platform === 'qq' ? ['start', 'status', 'status', 'status', 'cancel']
    : ['start', 'status', 'status', 'cancel']);
}

test('QQ polls through gateway and Canvas readiness', polling);
for (const terminal of ['connected', 'saved', 'duplicate', 'id_conflict']) {
  test(`WeCom stops polling at ${terminal}`, t => polling(t, 'wecom', terminal));
}

async function cancelLate(t, platform = 'qq') {
  const calls = [];
  let resolve;
  globalThis.window = new EventTarget();
  t.mock.method(globalThis, 'fetch', url => {
    calls.push(url.split('/').at(-1));
    return calls.length === 1 ? new Promise(done => { resolve = done; }) : Promise.resolve({ ok: true });
  });
  const close = openers[platform](dom(), () => {});
  close();
  resolve({ ok: true, json: async () => ({ session_id: 'late', status: 'waiting' }) });
  await flush();
  assert.deepEqual(calls, ['start', 'cancel']);
}
for (const platform of ['qq', 'wecom']) {
  test(`${platform} cancels a late session`, t => cancelLate(t, platform));
}

test('refresh and opening Channels do not open the scanner', async () => {
  const source = await readFile(new URL('./channels.js', import.meta.url), 'utf8');
  assert.match(source, /platformSel\.addEventListener\('change',[\s\S]*?platformSel\.value !== 'qq'[\s\S]*?openQQOnboarding\(form/);
  assert.doesNotMatch(source.match(/function _open\(\) \{[^}]+}/)[0], /openQQOnboarding/);
});

for (const platform of ['qq', 'wecom']) {
  for (const status of [403, 400, 502]) {
    test(`${platform}: HTTP ${status}, retry payloads and page-close cleanup`, async t => {
      globalThis.window = new EventTarget();
      const requests = [], timers = [], cleared = [];
      const states = [{ session_id: 'old', status: 'expired' }, { status: 'cancelled' },
        { session_id: 'new', status: 'waiting', qr_data_url: 'data:image/svg+xml;base64,abc' }, {}];
      t.mock.method(globalThis, 'setTimeout', callback => { timers.push(callback); return callback; });
      t.mock.method(globalThis, 'clearTimeout', timer => cleared.push(timer));
      t.mock.method(globalThis, 'fetch', async (url, options) => {
        requests.push({ url, ...options, body: options.body && JSON.parse(options.body) });
        return requests.length === 1 ? { ok: false, status, json: async () => {
          if (status === 502) throw new Error('invalid JSON');
          return { detail: '渠道 ID 已存在' };
        } } : { ok: true, json: async () => states.shift() };
      });
      const panel = dom();
      let closes = 0;
      const close = openers[platform](panel, () => { closes++; });
      await flush();
      const errorText = panel.querySelector('[role=status]').textContent;
      assert.match(errorText, status === 403 ? /身份验证/
        : platform === 'wecom' && status === 400 ? /渠道 ID 已存在/ : /无法完成/);
      for (let attempt = 0; attempt < 2; attempt++) {
        assert.equal(panel.querySelector('[data-retry]').hidden, false);
        await panel.querySelector('[data-retry]').onclick();
        await flush();
      }
      assert.equal(panel.querySelector('img').hidden, false);
      window.dispatchEvent(new Event('pagehide'));
      close();
      await flush();
      const startBody = platform === 'qq' ? undefined : { channel_id: 'test' };
      assert.deepEqual(requests.map(r => r.body),
        [startBody, startBody, { session_id: 'old' }, startBody, { session_id: 'new' }]);
      assert.deepEqual(requests.map(r => r.url.split('/').at(-1)), ['start', 'start', 'cancel', 'start', 'cancel']);
      assert.ok(requests.every(r => r.cache === 'no-store' && r.keepalive === r.url.endsWith('cancel')));
      assert.equal(closes, 1);
      assert.deepEqual(cleared, [timers[0]]);
    });
  }
}
