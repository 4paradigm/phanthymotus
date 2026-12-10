import assert from 'node:assert/strict';
import { test } from 'node:test';
import { initChannels } from './channels.js';
import { openWecomOnboarding } from './wecom-onboarding.js';

function dom() {
  const elements = new Map();
  for (const name of ['[role=status]', 'img', '[data-retry]', '[data-close]']) {
    elements.set(name, { removeAttribute(key) { delete this[key]; } });
  }
  return { querySelector: name => elements.get(name) };
}

const flush = () => new Promise(resolve => setImmediate(resolve));

test('QR stops polling on ID conflict without requiring a bot name', async t => {
  const panel = dom();
  const requests = [];
  const clock = [];
  globalThis.window = new EventTarget();
  t.mock.method(globalThis, 'setTimeout', callback => clock.push(callback));
  t.mock.method(globalThis, 'clearTimeout', () => {});
  t.mock.method(globalThis, 'fetch', async (url, options) => {
    requests.push({ url, body: JSON.parse(options.body) });
    return { ok: true, json: async () => ({ session_id: 'session', status: 'id_conflict' }) };
  });

  let closed = false;
  const close = openWecomOnboarding(panel, 'wecom', () => { closed = true; });
  await flush();
  assert.deepEqual(requests[0].body, { channel_id: 'wecom' });
  assert.match(panel.querySelector('[role=status]').textContent, /渠道 ID 已被使用/);
  assert.equal(panel.querySelector('[data-retry]').hidden, true);
  assert.equal(clock.length, 0);
  close();
  assert.equal(closed, true);
});

test('QR displays waiting and connected states', async t => {
  const panel = dom();
  const clock = [];
  const states = [
    { session_id: 'session', status: 'waiting', qr_data_url: 'data:image/svg+xml;base64,abc' },
    { session_id: 'session', status: 'connected', channel_id: 'wecom' },
  ];
  globalThis.window = new EventTarget();
  t.mock.method(globalThis, 'setTimeout', callback => clock.push(callback));
  t.mock.method(globalThis, 'clearTimeout', () => {});
  t.mock.method(globalThis, 'fetch', async () => ({ ok: true, json: async () => states.shift() }));
  const close = openWecomOnboarding(panel, 'wecom', () => {});
  await flush();
  assert.equal(panel.querySelector('img').hidden, false);
  clock.shift()();
  await flush();
  assert.match(panel.querySelector('[role=status]').textContent, /企业微信已连接/);
  assert.equal(panel.querySelector('img').hidden, true);
  assert.equal(clock.length, 0);
  close();
});

test('manual WeCom setup does not require a bot name', async t => {
  const elements = new Map();
  let formCreated = false;
  let formHtml = '';
  function element(id) {
    if (!elements.has(id)) {
      elements.set(id, {
        value: '', checked: false, disabled: false, textContent: 'Add', handlers: {},
        classList: { add() {}, remove() {}, toggle() {} },
        addEventListener(name, callback) { this.handlers[name] = callback; },
        querySelector() { return { textContent: '' }; },
        insertAdjacentHTML(_position, html) { formCreated = true; formHtml = html; },
        remove() {},
      });
    }
    return elements.get(id);
  }
  globalThis.document = {
    getElementById: id => id === 'channel-add-form' && !formCreated ? null : element(id),
  };
  globalThis.alert = message => { throw new Error(message); };
  t.after(() => { delete globalThis.document; delete globalThis.alert; });
  const requests = [];
  t.mock.method(globalThis, 'fetch', async (url, options) => {
    if (options?.body) requests.push({ url, body: JSON.parse(options.body) });
    return { ok: true, json: async () => ({ channels: [] }) };
  });

  initChannels();
  element('channel-form-platform').value = 'wecom';
  element('channel-form-id').value = 'wecom';
  element('channel-form-bot-id').value = 'bot-id';
  element('channel-form-wecom-secret').value = 'secret';
  element('channel-form-enabled').checked = true;
  element('channel-add-btn').handlers.click();
  assert.equal(formHtml.includes('channel-form-wecom-name'), false);
  await element('channel-form-submit').handlers.click();

  assert.equal(requests[0].url, '/api/channel/add');
  assert.deepEqual(requests[0].body.config, {
    bot_id: 'bot-id', secret: 'secret',
  });
});
