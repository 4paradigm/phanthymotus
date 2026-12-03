import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { runInNewContext } from 'node:vm';

const source = readFileSync(new URL('./canvas.js', import.meta.url), 'utf8');

function code(name) {
  const start = source.indexOf(`function ${name}(`);
  assert.notEqual(start, -1, `missing ${name}`);
  let depth = 0, i = source.indexOf('{', start);
  for (; i < source.length; i++) {
    if (source[i] === '{') depth++;
    else if (source[i] === '}' && --depth === 0) return source.slice(start, i + 1) + '\n';
  }
  throw new Error(`unclosed ${name}`);
}

function makePort(card, dir, idx, format, topic = '') {
  const el = {
    dataset: { dir, idx: String(idx), format, topic },
    classList: {
      classes: new Set(),
      add(c) { this.classes.add(c); },
      remove(c) { this.classes.delete(c); },
      has(c) { return this.classes.has(c); },
    },
    closest(sel) {
      if (sel === `.canvas-port.${dir}`) return el;
      if (sel === '.canvas-card') return card;
      return null;
    },
  };
  return el;
}

function makeCard(id, { inPorts = [], outPorts = [] } = {}) {
  const card = {
    dataset: { cardId: id },
    inPorts: [],
    outPorts: [],
    closest(sel) { return sel === '.canvas-card' ? card : null; },
    querySelector(sel) {
      const m = sel.match(/\.canvas-port\.(in|out)\[data-idx="([^"]+)"\]/);
      if (m) {
        const list = m[1] === 'in' ? card.inPorts : card.outPorts;
        return list.find(p => p.dataset.idx === m[2]) || null;
      }
      return null;
    },
    querySelectorAll(sel) {
      if (sel === '.canvas-port.in') return card.inPorts;
      if (sel === '.canvas-port.out') return card.outPorts;
      return [];
    },
  };
  card.inPorts = inPorts.map((p, i) => makePort(card, 'in', i, p.format, p.topic || ''));
  card.outPorts = outPorts.map((p, i) => makePort(card, 'out', i, p.format, p.topic || ''));
  return card;
}

test('wildcard input accepts any format, prefers exact match on card drop, and keeps direct target', () => {
  const handlers = {};
  const connections = [];
  let underPointer = null;

  const target = makeCard('dst', {
    inPorts: [{ format: '*' }, { format: 'image/jpeg' }, { format: '*' }],
  });

  const scope = {
    document: {
      addEventListener: (name, fn) => { handlers[name] = fn; },
      elementFromPoint: () => underPointer,
    },
    _viewport: { addEventListener() {}, querySelectorAll: () => [] },
    _connSvg: { classList: { remove() {} } },
    _cards: [],
    _connections: connections,
    _projectRunning: false,
    _resolveAllTopics() {},
    _scheduleRedraw() {},
    _saveLayout() {},
  };

  runInNewContext(
    code('_acceptsFormat') + code('_matchingInput') + code('_setupPortDrag') + '_setupPortDrag();',
    scope,
  );

  function drop(surface, format, topic) {
    underPointer = surface;
    scope._draggingConn = {
      fromCardId: 'src',
      fromPortEl: { dataset: { idx: '0' } },
      type: 'topic',
      format,
      topic,
    };
    handlers.pointerup({ clientX: 1, clientY: 1 });
  }

  drop(target, 'image/jpeg', '/cam_head');         // card drop prefers exact port (idx 1)
  drop(target, 'sensor/skeleton', '/joints');      // card drop falls back to first '*' (idx 0)
  drop(target, '', '/custom/raw');                 // empty format matches '*' (idx 0)
  drop(target.inPorts[2], 'image/jpeg', '/cam_l'); // direct drop on second '*' keeps idx 2
  drop(target.inPorts[1], 'audio/pcm-16k', '/mic');// direct drop on mismatched typed port rejected

  assert.deepEqual(
    connections.map(c => [c.fromTopic, c.format, c.toPortIdx]),
    [
      ['/cam_head', 'image/jpeg', '1'],
      ['/joints', 'sensor/skeleton', '0'],
      ['/custom/raw', '', '0'],
      ['/cam_l', 'image/jpeg', '2'],
    ],
  );
});

test('multi-wire wildcard port preserves each connection topic and format on resolve and inspect', () => {
  const srcA = makeCard('cam1', { outPorts: [{ format: 'image/jpeg', topic: '/cam/head' }] });
  const srcB = makeCard('cam2', { outPorts: [{ format: 'image/jpeg', topic: '/cam/wrist' }] });
  const srcC = makeCard('arm',  { outPorts: [{ format: 'sensor/skeleton', topic: '/arm/joints' }] });
  const rec  = makeCard('rec',  { inPorts:  [{ format: '*' }] });

  const connections = [
    { id: 'c1', fromCardId: 'cam1', fromPortIdx: '0', toCardId: 'rec', toPortIdx: '0', format: 'old', fromTopic: '' },
    { id: 'c2', fromCardId: 'cam2', fromPortIdx: '0', toCardId: 'rec', toPortIdx: '0', format: 'old', fromTopic: '' },
    { id: 'c3', fromCardId: 'arm',  fromPortIdx: '0', toCardId: 'rec', toPortIdx: '0', format: 'old', fromTopic: '' },
  ];

  const cards = [
    { id: 'cam1', mcpId: 'm', toolName: 'cam1', el: srcA, topicOut: [{ format: 'image/jpeg', topic: '/cam/head' }] },
    { id: 'cam2', mcpId: 'm', toolName: 'cam2', el: srcB, topicOut: [{ format: 'image/jpeg', topic: '/cam/wrist' }] },
    { id: 'arm',  mcpId: 'm', toolName: 'arm',  el: srcC, topicOut: [{ format: 'sensor/skeleton', topic: '/arm/joints' }] },
    { id: 'rec',  mcpId: 'p', toolName: 'recorder', el: rec, topicIn: [{ format: '*' }], topicOut: [] },
  ];

  const api = runInNewContext(
    code('_resolveAllTopics') + code('_collectInTopics')
    + '({ resolve: _resolveAllTopics, collect: _collectInTopics });',
    {
      _cards: cards,
      _connections: connections,
      _allMcps: [],
      _revalidateDerivedTopics() {},
    },
  );

  api.resolve();

  assert.deepEqual(
    connections.map(c => [c.fromTopic, c.format]),
    [
      ['/cam/head', 'image/jpeg'],
      ['/cam/wrist', 'image/jpeg'],
      ['/arm/joints', 'sensor/skeleton'],
    ],
  );
  assert.deepEqual(
    Array.from(api.collect('rec', rec), r => [r.topic, r.format]),
    [
      ['/cam/head', 'image/jpeg'],
      ['/cam/wrist', 'image/jpeg'],
      ['/arm/joints', 'sensor/skeleton'],
    ],
  );
});

test('wildcard card heals stale runtime topicIn back to "*" on poll and build', () => {
  let rebuilt = 0;
  const staleTopicIn = [{ topic: '/remote_control/mic', ros_type: 'audio_msgs/msg/AudioChunk' }];
  const liveSchema = [{ format: '*', desc: '任意 ROS 2 话题，可接多路' }];

  const cardEl = makeCard('rec', { inPorts: [{ format: '', topic: '/remote_control/mic' }] });
  cardEl.replaceWith = () => { rebuilt++; };
  const card = {
    id: 'rec',
    mcpId: 'p',
    toolName: 'recorder',
    driverName: 'perception-bundle',
    x: 0,
    y: 0,
    el: cardEl,
    topicIn: staleTopicIn,
    topicOut: [],
  };

  const mcps = [{
    id: 'p',
    server_name: 'perception-bundle',
    tools: [{
      name: 'recorder',
      type: 'processor',
      multiInstance: false,
      topic_in: liveSchema,
      topic_out: [],
    }],
  }];

  const api = runInNewContext(
    code('updateCanvasMcps') + '({ poll: updateCanvasMcps });',
    {
      _allMcps: [],
      _draggingCardId: null,
      _mcpsPendingRefresh: false,
      _cards: [card],
      _buildCardEl: c => makeCard(c.id, { inPorts: c.topicIn }),
      _makeDraggable() {},
      _syncGeometryObservers() {},
      _resolveAllTopics() {},
      _scheduleRedraw() {},
      _debouncedSave() {},
    },
  );

  api.poll(mcps);
  assert.equal(rebuilt, 1, 'card DOM should rebuild to restore wildcard socket');
  assert.equal(card.topicIn.length, 1);
  assert.equal(card.topicIn[0].format, '*');
  assert.equal(card.el.inPorts[0].dataset.format, '*');
});

