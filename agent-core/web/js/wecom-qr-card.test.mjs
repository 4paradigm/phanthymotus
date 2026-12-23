import assert from 'node:assert/strict';
import { test } from 'node:test';
import { initChannels } from './channels.js';

test('manual WeCom setup does not require a bot name', async t => {
  const elements = Object.create(null);
  let formHtml = '';
  const element = id => elements[id] ??= {
    value: '', checked: false, disabled: false, handlers: {}, classList: { add() {}, remove() {}, toggle() {} },
    addEventListener(name, callback) { this.handlers[name] = callback; },
    querySelector() { return { textContent: '' }; },
    insertAdjacentHTML(_position, html) { formHtml = html; },
    remove() {},
  };
  globalThis.document = {
    getElementById: id => id === 'channel-add-form' && !formHtml ? null : element(id),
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
  assert.deepEqual(requests[0].body.config, { bot_id: 'bot-id', secret: 'secret' });
});
