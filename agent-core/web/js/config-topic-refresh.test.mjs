import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { runInNewContext } from 'node:vm';
import { inputArgs, inputKey } from './topic-derive.js';
import { migrateRecorderInputs } from './recorder-layout.js';

const source = readFileSync(new URL('./canvas.js', import.meta.url), 'utf8');
function code(name) {
  const at = source.search(new RegExp(`(?:async )?function ${name}\\(`));
  return at < 0 ? '' : source.slice(at, source.indexOf('\n}\n', at) + 3);
}
function card(id, mcpId = 'robot', toolName = 'sensor') {
  const port = { dataset: { format: 'image/jpeg', topic: `/old/${id}`, staticTopic: `/old/${id}` } };
  const inPort = { dataset: { topic: '' } };
  return { id, mcpId, toolName, topicOut: [{ topic: `/old/${id}`, format: 'image/jpeg' }],
    topicOutFrom: inputKey([]), _topicFetchFor: inputKey([]),
    el: {
      querySelectorAll: selector => selector === '.canvas-port.in' ? [inPort] : [port],
      querySelector: selector => selector.startsWith('.canvas-port.out') ? port
        : selector.startsWith('.canvas-port.in') ? inPort
        : selector === '.canvas-card-driver' ? {} : null,
      replaceWith() {},
    }, port, inPort };
}
// Minimal DOM surface: parse the actual renderer's ports and replace real nodes,
// rather than returning the previous element when the card is rebuilt.
class Element {
  constructor() { this.dataset = {}; this.style = {}; this.children = []; this.nodes = {}; this.ports = []; }
  set innerHTML(html) {
    this.html = html;
    this.ports = [...html.matchAll(/<div class="canvas-port (in|out)[^"]*"([^>]*)>/g)].map(m => {
      const port = new Element();
      for (const attr of m[2].matchAll(/data-([a-z-]+)="([^"]*)"/g)) {
        port.dataset[attr[1].replace(/-([a-z])/g, (_, c) => c.toUpperCase())] = attr[2];
      }
      return port;
    });
  }
  querySelectorAll(selector) {
    if (selector === '.canvas-port.in' || selector === '.canvas-port.out') {
      return this.ports.filter(p => p.dataset.dir === selector.split('.').at(-1));
    }
    return [];
  }
  querySelector(selector) {
    if (selector.startsWith('.canvas-port.')) {
      const idx = selector.match(/data-idx="([^\"]+)"/);
      return this.querySelectorAll(selector.split('[')[0]).find(p => !idx || p.dataset.idx === idx[1]) || null;
    }
    const cls = selector.slice(1);
    return this.html?.includes(cls) ? (this.nodes[selector] ||= new Element()) : null;
  }
  addEventListener() {}
  appendChild(el) { el.parent = this; this.children.push(el); }
  replaceWith(el) { const i = this.parent?.children.indexOf(this); if (i >= 0) { this.parent.children[i] = el; el.parent = this.parent; } }
  remove() { if (this.parent) this.parent.children = this.parent.children.filter(c => c !== this); }
}

function refreshHarness(cards, fetch, connections = [], { dom = false, metadata = [], revalidate = false } = {}) {
  const document = new EventTarget();
  document.createElement = () => new Element();
  const viewport = new Element();
  let changes = 0, saves = 0, persisted;
  const stopped = [];
  document.addEventListener('canvas-topics-updated', () => { changes++; });
  const scope = {
    _cards: cards, inputArgs, inputKey, migrateRecorderInputs, document, Event, console,
    _allMcps: metadata, _draggingCardId: null, _connections: connections,
    _inputTopicsFor: () => [], _revalidateDerivedTopics() {}, _scheduleRedraw() {},
    _buildCardEl: c => cards.find(old => old.id === c.id).el,
    _makeDraggable() {}, _syncGeometryObservers() {}, _syncEmptyState() {},
    _debouncedSave() { saves++; },
    _viewport: viewport, _isEditor: true, _clearing: false, _layoutGen: 0, _pendingLayoutSaves: new Set(),
    _triggerAction: (...args) => stopped.push(args),
    _sessionId: 'editor', _execConnections: [], AbortController, setTimeout, clearTimeout,
    _zoom: 1, _tx: 0, _ty: 0, _updateEditorUI() {},
    fetch: async (url, init) => {
      if (url === '/api/canvas/layout') {
        if (init) persisted = JSON.parse(init.body);
        return { ok: true, status: 200, json: async () => ({ data: persisted, editor: 'editor' }) };
      }
      return fetch(url, init);
    },
  };
  const api = runInNewContext(
    (dom ? code('_fmtColorClass') + code('_esc') + code('_buildCardEl') : '')
    + (revalidate ? code('_inputTopicsFor') + code('_revalidateDerivedTopics') : '')
    + code('_parseMcpCallResult') + code('_fetchTopicsFromDriver') + code('_refreshConfiguredTopics')
    + code('_acceptsFormat') + code('_matchingInput') + code('_collectInTopics')
    + code('_removeTopicConnection') + code('_autoStopOnDisconnect')
    + code('updateCanvasMcps') + code('_resolveAllTopics') + code('_addCard') + code('_saveLayout') + code('_writeLayout') + code('_reloadLayout')
    + `\n({ refresh: _refreshConfiguredTopics, info: _fetchTopicsFromDriver, poll: updateCanvasMcps,
      matching: _matchingInput, details: _collectInTopics, disconnect: _removeTopicConnection,
      add: _addCard, save: _saveLayout, reload: _reloadLayout, resolve: _resolveAllTopics, cards: () => _cards });`, scope);
  let listener, refreshing;
  const at = source.indexOf('  onMotusEvent(null, (event) => {');
  runInNewContext(source.slice(at, source.indexOf('\n  });', at) + 6), {
    onMotusEvent: (_mcp, fn) => { listener = fn; },
    _refreshConfiguredTopics: payload => { refreshing = api.refresh(payload); },
  });
  return { ...api, stopped, changes: () => changes, saves: () => saves, persisted: () => persisted,
    config(payload) { listener({ type: 'tool_config_updated', payload }); return refreshing; } };
}
const reply = topic => ({ json: async () => ({ code: 200,
  data: { topic_out: [{ topic, format: 'image/jpeg' }] } }) });

// Catch the save->refresh break: valid cached inputs must not suppress this read.
test('configuration update refetches every matching instance, updates ports and saves topics', async () => {
  const cards = [card('a'), card('b'), card('other-driver', 'other'), card('other-tool', 'robot', 'asr')];
  const reads = [];
  const p = refreshHarness(cards, async (_url, init) => {
    const args = JSON.parse(init.body).arguments;
    reads.push(args.instance_id);
    return reply(`/new/${args.instance_id}`);
  });
  assert.equal(typeof p.refresh, 'function');
  await p.config({ mcp_id: 'robot', tool: 'sensor', instance_id: 'a' });
  assert.deepEqual(reads.sort(), ['a', 'b']);
  assert.equal(cards[0].topicOut[0].topic, '/new/a');
  assert.equal(cards[1].port.dataset.topic, '/new/b');
  assert.equal(cards[2].topicOut[0].topic, '/old/other-driver');
  assert.equal(p.changes(), 2);
  assert.equal(p.saves(), 2);
});

test('older in-flight info cannot overwrite a post-config refresh', async () => {
  const c = card('a');
  c._topicFetchFor = null;
  const pending = [];
  const p = refreshHarness([c], () => new Promise(resolve => pending.push(resolve)));
  const old = p.info(c, []);
  const fresh = p.info(c, [], { force: true });
  assert.equal(pending.length, 2, 'config changes bypass input-topic cache');
  pending[1](reply('/new/right_rgb'));
  await fresh;
  pending[0](reply('/old/left_rgb'));
  await old;
  assert.equal(c.topicOut[0].topic, '/new/right_rgb');
  assert.equal(c.port.dataset.topic, '/new/right_rgb');
  assert.equal(p.changes(), 1);
});

test('failed info refresh preserves previously verified topics and names', async () => {
  const c = card('a');
  c._topicFetchFor = null;
  const p = refreshHarness([c], async () => ({ json: async () => ({ code: 503 }) }));
  await p.info(c, [], { force: true });
  assert.equal(c.topicOut[0].topic, '/old/a');
  assert.equal(p.changes(), 0);
});

test('state-only info preserves output bindings without marking static topics as verified', async () => {
  const c = card('a');
  delete c.topicOutFrom;
  const p = refreshHarness([c], async () => ({ json: async () => ({ code: 200, data: { state: 'running' } }) }));
  await p.info(c, [], { force: true });
  assert.equal(c.topicOut[0].topic, '/old/a');
  assert.equal(c.port.dataset.topic, '/old/a');
  assert.equal(c.topicOutFrom, undefined);
  assert.equal(p.saves(), 0);
  assert.equal(p.changes(), 0);
});

function staticMetadata() {
  return [{ id: 'robot', tools: [{ name: 'sensor', type: 'sensor', multiInstance: false,
    topic_out: [{ topic: '/old/a', format: 'image/jpeg' }] }] }];
}

test('metadata poll cannot undo config-dependent info topics or downstream bindings', async () => {
  const source = card('a'), downstream = card('b', 'robot', 'asr');
  const edge = { fromCardId: 'a', fromPortIdx: 0, toCardId: 'b', toPortIdx: 0 };
  const p = refreshHarness([source, downstream], async () => reply('/new/output'), [edge]);
  await p.info(source, [], { force: true });
  p.poll(staticMetadata());
  assert.equal(source.topicOut[0].topic, '/new/output');
  assert.equal(source.port.dataset.topic, '/new/output');
  assert.equal(downstream.inPort.dataset.topic, '/new/output');
  assert.equal(edge.fromTopic, '/new/output');
});

test('explicit empty outputs clear bindings and stay empty through metadata polling', async () => {
  const c = card('a');
  const p = refreshHarness([c], async () => ({ json: async () => ({ code: 200, data: { topic_out: [] } }) }));
  await p.info(c, [], { force: true });
  p.poll(staticMetadata());
  assert.equal(c.topicOut.length, 0);
  assert.equal(c.port.dataset.topic, '');
  assert.equal(p.changes(), 1);
});

test('unverified static declarations still follow the metadata poll', () => {
  const c = card('a');
  delete c.topicOutFrom;
  const p = refreshHarness([c], async () => reply('/unused'));
  const metadata = staticMetadata();
  metadata[0].tools[0].topic_out[0].topic = '/metadata/new';
  p.poll(metadata);
  assert.equal(c.topicOut[0].topic, '/metadata/new');
  assert.equal(c.port.dataset.topic, '/metadata/new');
});

test('state-only info allows a successful retry for the same input without force', async () => {
  const c = card('a');
  let reads = 0;
  const p = refreshHarness([c], async () => ++reads === 1
    ? { json: async () => ({ code: 200, data: { state: 'loading' } }) } : reply('/new/retried'));
  await p.info(c, ['/new/input']);
  assert.equal(c.topicOut[0].topic, '/old/a');
  await p.info(c, ['/new/input']);
  assert.equal(reads, 2);
  assert.equal(c.topicOut[0].topic, '/new/retried');
});

function domHarness() {
  let output = [{ topic: '/live/rgb', format: 'image/jpeg' }, { topic: '/live/depth', format: 'image/depth-zlib' }];
  const metadata = staticMetadata();
  metadata[0].tools[0].topic_out = [...output];
  const p = refreshHarness([], async () => ({ json: async () => ({ code: output === 'offline' ? 503 : 200, data: output === null
    ? { state: 'idle' } : { topic_out: output } }) }), [], { dom: true, metadata });
  p.add({ id: 'a', mcpId: 'robot', toolName: 'sensor', x: 0, y: 0 }, false);
  return { ...p, metadata, output: value => { output = value; } };
}
const ports = card => Array.from(card.el.querySelectorAll('.canvas-port.out'));

test('actual renderer removes ports for an explicit empty output and updates format-only geometry', async () => {
  const p = domHarness();
  const c = p.cards()[0];
  await p.info(c, [], { force: true });
  assert.equal(ports(c).length, 2);
  p.output([{ format: 'audio/pcm-16k' }, { format: 'text' }]);
  await p.info(c, [], { force: true });
  assert.deepEqual(ports(c).map(port => port.dataset.format), ['audio/pcm-16k', 'text']);
  assert.ok(ports(c).every(port => port.dataset.topic === ''));
  p.output([]);
  await p.info(c, [], { force: true });
  assert.equal(ports(c).length, 0);
  p.output([{ format: 'audio/pcm-16k' }]);
  await p.info(c, [], { force: true });
  assert.deepEqual(ports(c).map(port => port.dataset.format), ['audio/pcm-16k']);
  assert.equal(ports(c)[0].dataset.topic, '');
});

for (const mode of [null, 'offline']) {
  test(`explicit empty outputs survive save/reload with ${mode === null ? 'state-only info' : 'offline driver'}`, async () => {
    const p = domHarness();
    p.output([]);
    await p.info(p.cards()[0], [], { force: true });
    await p.save();
    p.output(mode);
    await p.reload();
    await p.info(p.cards()[0], [], { force: true });
    p.poll(p.metadata);
    const c = p.cards()[0];
    assert.equal(c.topicOut.length, 0);
    assert.equal(ports(c).length, 0);
    assert.equal(p.persisted().cards[0].topicOutFrom, '', 'preserve the verified empty-input signature');
  });
}

test('format-only outputs remain authoritative when metadata forces a card rebuild', async () => {
  const p = domHarness();
  p.output([{ format: 'audio/pcm-16k' }]);
  await p.info(p.cards()[0], [], { force: true });
  p.metadata[0].tools[0].topic_in = [{ topic: '/input', format: 'text' }];
  p.poll(p.metadata);
  assert.deepEqual(ports(p.cards()[0]).map(port => port.dataset.format), ['audio/pcm-16k']);
});

test('legacy empty layouts without provenance still initialize from static declarations', async () => {
  const metadata = staticMetadata();
  const p = refreshHarness([], async () => ({ json: async () => ({ code: 503 }) }), [], { dom: true, metadata });
  p.add({ id: 'a', mcpId: 'robot', toolName: 'sensor', topicOut: [] }, false);
  assert.equal(ports(p.cards()[0]).length, 1);
  assert.equal(p.cards()[0].topicOut[0].topic, '/old/a');
  await p.save();
  assert.equal('topicOutFrom' in p.persisted().cards[0], false);
});

test('restored processors revalidate saved output provenance once per page', async () => {
  let reads = 0;
  const metadata = [{ id: 'robot', tools: [{ name: 'tts', type: 'processor', multiInstance: true,
    topic_out: [{ format: 'audio/pcm-16k' }] }] }];
  const p = refreshHarness([], async () => { reads++; return reply('/new/default'); }, [],
    { dom: true, metadata, revalidate: true });
  p.add({ id: 'a', mcpId: 'robot', toolName: 'tts', topicOut: [], topicOutFrom: '' }, false);
  p.resolve();
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(reads, 1, 'persisted provenance is not proof of a query in the new page');
  assert.equal(p.cards()[0].topicOut[0].topic, '/new/default');
  p.resolve();
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(reads, 1, 'successful same-input verification stays cached');
});

test('reloading an old layout maps all source wires to the one wildcard socket and keeps their formats', async () => {
  const oldInputs = [{ format: 'image/jpeg', topic: '/old/rgb' }, { format: 'sensor/skeleton', topic: '/old/joints' }];
  const metadata = [{ id: 'robot', tools: [
    { name: 'recorder', type: 'processor', multiInstance: false, topic_in: oldInputs },
    { name: 'source', type: 'processor', multiInstance: true, topic_out: [
      { topic: '/cam', format: 'image/jpeg' }, { topic: '/arm', format: 'sensor/skeleton' }] },
    { name: 'typed', type: 'processor', multiInstance: true, topic_in: [{ format: 'image/jpeg' }] },
  ] }];
  const edges = ['image/jpeg', 'sensor/skeleton'].map((format, i) => ({
    id: 'wire' + i, fromCardId: 'src', toCardId: 'sink', fromPortIdx: String(i), toPortIdx: i, format,
  }));
  const p = refreshHarness([], async () => ({ json: async () => ({ code: 200, data: { state: 'idle' } }) }),
    edges, { dom: true, metadata });
  p.add({ id: 'src', mcpId: 'robot', toolName: 'source' }, false);
  p.add({ id: 'sink', mcpId: 'robot', toolName: 'recorder', topicIn: oldInputs }, false);
  const instanceInputs = [{ format: 'image/jpeg', topic: '/own/input' }];
  p.add({ id: 'typed', mcpId: 'robot', toolName: 'typed', topicIn: instanceInputs }, false);
  p.resolve();
  await p.save();
  const original = structuredClone(p.persisted());
  metadata[0].tools[0].topic_in = [{ format: '*' }];
  metadata[0].tools[2].topic_in = [{ format: 'audio/pcm-16k', topic: '/registry/default' }];
  p.poll(metadata); // A driver can announce the new schema after the canvas is already open.
  assert.deepEqual(p.cards()[2].topicIn, instanceInputs, 'ordinary multi-instance card retains its inputs');
  assert.equal(p.cards()[1].el.querySelectorAll('.canvas-port.in').length, 1);
  assert.equal(p.cards()[1].topicIn[0].format, '*');

  // Import/restore the previously saved schema, including numeric index 1 and cached real topic paths.
  Object.assign(p.persisted(), original);
  await p.reload();
  const [, sink, typed] = p.cards();
  const [socket] = sink.el.querySelectorAll('.canvas-port.in');
  assert.equal(sink.el.querySelectorAll('.canvas-port.in').length, 1);
  for (const format of ['image/jpeg', 'sensor/skeleton', 'audio/pcm-16k', '', '*']) {
    assert.equal(p.matching(sink.el, format), socket);
  }
  assert.equal(p.matching(typed.el, 'sensor/skeleton'), undefined, 'typed input rejects mismatches');
  assert.equal(p.matching(typed.el, 'image/jpeg'), typed.el.querySelectorAll('.canvas-port.in')[0]);
  assert.equal(typed.topicIn[0].topic, '/own/input', 'reloading keeps the saved instance input');
  assert.deepEqual(Array.from(p.details(sink.id, sink.el), d => [d.topic, d.format]),
                   [['/cam', 'image/jpeg'], ['/arm', 'sensor/skeleton']]);
  await p.save();
  assert.deepEqual(p.persisted().connections.map(c => [c.toPortIdx, c.fromTopic, c.format]), [
    ['0', '/cam', 'image/jpeg'], ['0', '/arm', 'sensor/skeleton'],
  ]);
  assert.equal(p.persisted().cards[1].topicIn.length, 1);
  p.disconnect('wire1');
  assert.equal(p.stopped.length, 0, 'one source still feeds this socket');
  p.disconnect('wire0');
  assert.deepEqual(p.stopped.map(([device, tool, action]) => [device, tool, action]), [['robot', 'recorder', 'stop']]);
});

test('legacy recorder migration only updates wires with a matching original socket', async () => {
  const oldInputs = [{ format: 'image/jpeg' }, { format: 'sensor/skeleton' }];
  const recorder = { name: 'recorder', type: 'processor', topic_in: oldInputs };
  const other = { name: 'other', type: 'processor', multiInstance: true, topic_in: oldInputs };
  const metadata = [{ id: 'robot', tools: [
    { name: 'source', type: 'processor', multiInstance: true, topic_out: [
      { format: 'image/jpeg', topic: '/cam' }, { format: 'sensor/skeleton', topic: '/arm' },
    ] },
    recorder, other,
  ] }];
  const slots = [
    ['old', 0, 'image/jpeg'], ['old', '1', 'sensor/skeleton'],
    ['old', 72, 'sensor/skeleton'], ['old', '1', 'image/jpeg'], ['old', '01', 'sensor/skeleton'],
    ['other', 1, 'sensor/skeleton'], ['other', 72, 'sensor/skeleton'],
  ];
  const edges = slots.map(([toCardId, toPortIdx, format], i) => ({
    id: 'wire' + i, fromCardId: 'src', fromPortIdx: format === 'image/jpeg' ? '0' : '1', toCardId, toPortIdx, format,
  }));
  const p = refreshHarness([], async () => ({ json: async () => ({ code: 503 }) }), edges, { dom: true, metadata });
  p.add({ id: 'src', mcpId: 'robot', toolName: 'source' }, false);
  p.add({ id: 'old', mcpId: 'robot', toolName: 'recorder', topicIn: oldInputs }, false);
  p.add({ id: 'other', mcpId: 'robot', toolName: 'other', topicIn: oldInputs }, false);
  await p.save();
  const original = structuredClone(p.persisted());
  recorder.topic_in = [{ format: '*' }];
  other.topic_in = [{ format: '*' }];
  const pendingSaves = p.saves();
  p.poll(metadata);
  assert.ok(p.saves() > pendingSaves, 'the live migration schedules a layout save');
  assert.equal(p.cards()[1].el.querySelectorAll('.canvas-port.in').length, 1, 'the live migration redraws the socket');
  await p.save();
  const expected = ['0', '0', 72, '1', '01', 1, 72];
  assert.deepEqual(p.persisted().connections.map(edge => edge.toPortIdx), expected);
  assert.deepEqual(p.cards()[2].topicIn, oldInputs, 'another tool keeps its instance sockets');
  Object.assign(p.persisted(), original);
  await p.reload();
  await p.save();
  assert.deepEqual(p.persisted().connections.map(edge => edge.toPortIdx), expected);

  // Once already migrated, even an apparently valid old slot is not evidence of a legacy wire.
  p.persisted().connections[1].toPortIdx = '1';
  await p.reload();
  await p.save();
  assert.equal(p.persisted().connections[1].toPortIdx, '1');
});

test('a different saved recorder port signature does not qualify for migration', async () => {
  const old = [{ format: 'sensor/skeleton', topic: '/joints' }, { format: 'image/jpeg', topic: '/cam' }];
  const metadata = [{ id: 'robot', tools: [{ name: 'recorder', type: 'processor', topic_in: [{ format: '*' }] }] }];
  const p = refreshHarness([], async () => ({ json: async () => ({ code: 503 }) }), [], { dom: true, metadata });
  p.add({ id: 'sink', mcpId: 'robot', toolName: 'recorder', topicIn: old }, false);
  p.poll(metadata);
  assert.deepEqual(p.cards()[0].topicIn, old);
  await p.save();
  await p.reload();
  assert.deepEqual(p.cards()[0].topicIn, old);
});

test('importing a card with null saved inputs restores its declared wildcard port', async () => {
  const metadata = [{ id: 'robot', tools: [{ name: 'recorder', type: 'processor', topic_in: [{ format: '*' }] }] }];
  const p = refreshHarness([], async () => ({ json: async () => ({ code: 503 }) }), [], { dom: true, metadata });
  p.add({ id: 'sink', mcpId: 'robot', toolName: 'recorder', topicIn: null }, false);
  const [sink] = p.cards();
  assert.equal(p.matching(sink.el, 'image/jpeg')?.dataset.format, '*');
  await p.save();
  assert.equal(p.persisted().cards[0].topicIn[0].format, '*');
});

test('mixed wildcard inputs preserve each chosen socket, source topic and format through save and reload', async () => {
  const outputs = [
    { topic: '/left', format: 'image/jpeg' }, { topic: '/right', format: 'image/jpeg' },
    { topic: '/joints', format: 'sensor/skeleton' }, { topic: '/vendor/raw', format: '' },
  ];
  const inputs = [{ format: '*' }, { format: 'image/jpeg' }, { format: '*' }];
  const metadata = [{ id: 'robot', tools: [
    { name: 'source', type: 'processor', multiInstance: true, topic_out: outputs },
    { name: 'sink', type: 'processor', topic_in: inputs },
  ] }];
  const slots = ['2', '1', '0', '2'];
  const edges = outputs.map((out, i) => ({
    id: 'wire' + i, fromCardId: 'src', fromPortIdx: String(i), toCardId: 'dst', toPortIdx: slots[i],
    fromTopic: '/obsolete', format: i === 1 ? out.format : 'obsolete',
  }));
  const p = refreshHarness([], async () => ({ json: async () => ({ code: 503 }) }), edges, { dom: true, metadata });
  p.add({ id: 'src', mcpId: 'robot', toolName: 'source' }, false);
  p.add({ id: 'dst', mcpId: 'robot', toolName: 'sink' }, false);
  p.resolve();
  await p.save();
  await p.reload();
  await p.save();
  const sink = p.cards()[1];
  const [first, exact] = sink.el.querySelectorAll('.canvas-port.in');
  assert.equal(p.matching(sink.el, 'image/jpeg'), exact);
  assert.equal(p.matching(sink.el, 'sensor/skeleton'), first);
  assert.equal(p.matching(sink.el, ''), first);
  assert.deepEqual(Array.from(p.details(sink.id, sink.el), d => [d.topic, d.format]),
                   outputs.map(d => [d.topic, d.format]));
  assert.deepEqual(p.persisted().connections.map(d => [d.toPortIdx, d.fromTopic, d.format]),
                   outputs.map((d, i) => [slots[i], d.topic, d.format]));
});

test('an unchanged mixed input layout keeps instance topic paths on restore and poll', () => {
  const saved = [{ format: '*', topic: '/instance/any' }, { format: 'text', topic: '/instance/text' }];
  const tool = { name: 'processor', type: 'processor', multiInstance: true,
    topic_in: [{ format: '*' }, { format: 'text' }] };
  const metadata = [{ id: 'robot', tools: [tool] }];
  const p = refreshHarness([], async () => { throw Error('Unexpected driver call'); }, [], { dom: true, metadata });
  p.add({ id: 'dst', mcpId: 'robot', toolName: 'processor', topicIn: saved }, false);
  assert.deepEqual(p.cards()[0].topicIn, saved);
  tool.topic_in = [{ format: '*', desc: 'new label' }, { format: 'text' }];
  p.poll(metadata);
  assert.deepEqual(p.cards()[0].topicIn, saved);
});

test('a third-party instance keeps its chosen wildcard socket when registry ports are reordered', async () => {
  const original = [{ format: '*' }, { format: 'image/jpeg' }];
  const mixed = { name: 'mixed', type: 'processor', multiInstance: true, topic_in: original };
  const metadata = [{ id: 'robot', tools: [
    { name: 'source', type: 'processor', multiInstance: true, topic_out: [{ format: 'sensor/skeleton', topic: '/joints' }] }, mixed,
  ] }];
  const edge = { id: 'wire', fromCardId: 'src', fromPortIdx: '0', toCardId: 'dst', toPortIdx: '0',
    fromTopic: '/joints', format: 'sensor/skeleton' };
  const p = refreshHarness([], async () => ({ json: async () => ({ code: 503 }) }), [edge], { dom: true, metadata });
  p.add({ id: 'src', mcpId: 'robot', toolName: 'source' }, false);
  p.add({ id: 'dst', mcpId: 'robot', toolName: 'mixed', topicIn: original }, false);
  mixed.topic_in = [{ format: 'image/jpeg' }, { format: '*' }];
  p.poll(metadata);
  function assertOriginalBinding() {
    const sink = p.cards()[1];
    assert.equal(sink.el.querySelectorAll('.canvas-port.in')[0].dataset.format, '*');
    assert.deepEqual(Array.from(p.details('dst', sink.el), row => [row.topic, row.format]),
                     [['/joints', 'sensor/skeleton']]);
  }
  assertOriginalBinding();
  await p.save();
  await p.reload();
  assertOriginalBinding();
});

test('an unresolved wildcard source keeps its saved topic until info confirms the output is gone', async () => {
  const metadata = [{ id: 'robot', tools: [
    { name: 'source', type: 'processor', multiInstance: true, topic_out: [{ format: 'image/jpeg' }] },
    { name: 'recorder', type: 'processor', multiInstance: false, topic_in: [{ format: '*' }] },
  ] }];
  const edge = { id: 'wire', fromCardId: 'src', fromPortIdx: '0', toCardId: 'dst', toPortIdx: '0',
    fromTopic: '/last-known', format: 'image/jpeg' };
  let response = { code: 503 };
  const p = refreshHarness([], async () => ({ json: async () => response }), [edge], { dom: true, metadata });
  p.add({ id: 'src', mcpId: 'robot', toolName: 'source' }, false);
  p.add({ id: 'dst', mcpId: 'robot', toolName: 'recorder' }, false);
  const [source, sink] = p.cards();
  const details = () => Array.from(p.details(sink.id, sink.el), d => d.topic).filter(Boolean);
  p.resolve();
  for (const unavailable of [{ code: 503 }, { code: 200, data: { state: 'loading' } }]) {
    response = unavailable;
    await p.info(source, [], { force: true });
    p.resolve();
    assert.equal(edge.fromTopic, '/last-known');
    assert.deepEqual(details(), ['/last-known']);
  }
  response = { code: 200, data: { topic_out: [] } };
  await p.info(source, [], { force: true });
  await p.save();
  assert.equal(p.persisted().connections[0].fromTopic, '');
  assert.deepEqual(details(), []);
  response = { code: 503 };
  await p.reload();
  await p.save();
  assert.equal(p.persisted().connections[0].fromTopic, '', 'offline reload does not resurrect a withdrawn source');
});

test('card drops prefer an exact match, explicit drops keep their socket, and typed mismatches are rejected', () => {
  const handlers = {};
  const connections = [];
  let underPointer, running = false;
  const targetCard = new Element();
  targetCard.dataset.cardId = 'sink';
  targetCard.closest = selector => selector === '.canvas-card' ? targetCard : null;
  const ports = ['*', 'image/jpeg', '*'].map((format, idx) => {
    const port = new Element();
    port.dataset = { idx: String(idx), format, dir: 'in' };
    port.closest = selector => selector === '.canvas-card' ? targetCard : port;
    return port;
  });
  targetCard.ports = ports;
  const scope = {
    document: { addEventListener: (name, fn) => { handlers[name] = fn; }, elementFromPoint: () => underPointer },
    _viewport: { addEventListener() {}, querySelectorAll: () => [] }, _connSvg: { classList: { remove() {} } },
    _cards: [], _connections: connections, _refuseEdit: () => running, _projectRunning: false,
    _resolveAllTopics() {}, _scheduleRedraw() {}, _saveLayout() {},
  };
  runInNewContext(code('_acceptsFormat') + code('_matchingInput') + code('_setupPortDrag') + '_setupPortDrag();', scope);
  function drop(surface, format, topic) {
    underPointer = surface;
    scope._draggingConn = { fromCardId: 'src', fromPortEl: { dataset: { idx: '2' } }, type: 'topic', format, topic };
    handlers.pointerup({ clientX: 1, clientY: 1 });
  }
  drop(targetCard, 'image/jpeg', '/cam');     // Exact input behind the first wildcard.
  drop(targetCard, 'sensor/skeleton', '/arm');
  drop(ports[2], 'image/jpeg', '/other-cam'); // Explicit wildcard beside an exact match.
  drop(ports[2], '', '/vendor/telemetry');
  drop(ports[1], 'audio/pcm-16k', '/rejected'); // Do not silently reroute an explicit mismatch.
  running = true; // Project started after pointerdown.
  drop(ports[0], 'audio/pcm-16k', '/locked');
  assert.deepEqual(connections.map(c => [c.fromTopic, c.format, c.toPortIdx]), [
    ['/cam', 'image/jpeg', '1'], ['/arm', 'sensor/skeleton', '0'],
    ['/other-cam', 'image/jpeg', '2'], ['/vendor/telemetry', '', '2'],
  ]);
});
