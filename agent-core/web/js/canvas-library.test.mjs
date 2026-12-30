import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { runInNewContext } from 'node:vm';
import { removeOfflineCard } from './offline-canvas.js';

const source = readFileSync(new URL('./canvas.js', import.meta.url), 'utf8');
const handler = source.match(/async function _changeCanvas\([\s\S]*?\n\}/)[0];
const display = source.match(/function _displayLibrary\([\s\S]*?\n\}/)[0];

test('offline removal drops only the selected card, its links and its instance config', () => {
  const kept = {id: 'b', mcpId: 'dev', toolName: 'screen'};
  const edge = {fromCardId: 'b', toCardId: 'b'};
  const layout = {cards: [{...kept, id: 'a'}, kept], connections: [{fromCardId: 'a', toCardId: 'b'}, edge],
    execConnections: [{fromCardId: 'b', toCardId: 'a'}]};
  const configs = {'dev:screen:a': {}, 'dev:screen:b': {}, 'dev:screen': {}};
  removeOfflineCard(layout, configs, 'a');
  assert.deepEqual(layout, {cards: [kept], connections: [edge], execConnections: []});
  assert.deepEqual(configs, {'dev:screen:b': {}, 'dev:screen': {}});
});

function fixture(overrides = {}) {
  const calls = [];
  const ctx = {
    _library: {names: {target: '另一张画布'}, generation: 'version'}, _sessionId: 'editor',
    _changingCanvas: false, _clearing: false, _isEditor: true, _layoutNeedsRetry: true,
    _saveTimer: null, _pendingLayoutSaves: new Set(), clearTimeout,
    document: {documentElement: {dataset: {}}, body: {}, getElementById: () => null},
    _projectEditLockReason: () => '', _ensureEdit: async () => true,
    _saveLayout: async () => { calls.push('save'); return false; },
    _showToast: message => calls.push(message), _stopProject: () => calls.push('retry'),
    confirm: () => true, fetch: async () => { calls.push('switch'); return {ok: true}; },
    location: {reload: () => calls.push('reload')}, ...overrides,
  };
  const change = runInNewContext(handler + '\n_changeCanvas', ctx);
  return {ctx, calls, change: (action = 'switch') => change(action, 'target')};
}

for (const consent of [true, false]) {
  test(`copy after an unconfirmed stop stays on the current canvas (consent=${consent})`, async () => {
    const requests = [];
    const library = {active: 'showroom', protected: true};
    const {ctx, calls, change} = fixture({
      _layoutNeedsRetry: false, prompt: () => '开发', confirm: () => consent,
      _displayLibrary: state => assert.equal(state, library), _updateEditorUI: () => {},
      fetch: async (_, options) => {
        const {action} = JSON.parse(options.body);
        requests.push(action);
        if (action === 'copy') return {ok: false, headers: {get: () => 'unconfirmed'}, json: async () => ({detail: '待确认'})};
        return {ok: true, json: async () => ({library})};
      },
    });
    await change('copy');
    assert.deepEqual(requests, consent ? ['copy', 'snapshot'] : ['copy']);
    assert.deepEqual(calls, consent ? ['副本「开发」已保存，可在画布列表离线编辑'] : []);
    assert.equal(ctx.document.body.inert, false);
  });
}

test('an unsuccessful save leaves the current canvas open and interactive', async () => {
  const {ctx, calls, change} = fixture();
  await change();
  assert.deepEqual(calls, ['save', '当前画布未保存，未切换']);
  assert.equal(ctx.document.body.inert, false);
});

test('reusing a copy name opens the existing offline canvas without creating or replacing it', async () => {
  const opened = [];
  const {calls, change} = fixture({prompt: () => ' 另一张画布 ', _openOffline: id => opened.push(id)});
  await change('copy');
  assert.deepEqual(opened, ['target']);
  assert.deepEqual(calls, []);
});

test('a canvas protected by the server is never pre-saved before switching', async () => {
  const {ctx, calls, change} = fixture();
  runInNewContext(display + '\n_displayLibrary', ctx)({...ctx._library, active: 'custom', protected: true});
  assert.equal(ctx.document.documentElement.dataset.canvasProtected, 'yes');
  await change();
  assert.deepEqual(calls, ['switch', 'reload']);
});

for (const retry of [true, false]) {
  test(`unconfirmed stop names the device and only retries with consent (${retry})`, async () => {
    const reason = '上次停止未确认：device / sensor。请检查设备连接后重试停止，再切换画布';
    const questions = [];
    const {ctx, calls, change} = fixture({
      _layoutNeedsRetry: false,
      fetch: async () => ({ok: false, headers: {get: name => name === 'X-Canvas-Stop-State' ? 'unconfirmed' : null},
        json: async () => ({detail: reason})}),
      confirm: text => { questions.push(text); return questions.length === 1 || retry; },
    });
    await change();
    assert.ok(questions[1].includes(reason));
    assert.deepEqual(calls, [retry ? 'retry' : reason]);
    assert.equal(ctx.document.body.inert, false);
  });
}
