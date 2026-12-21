import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { runInNewContext } from 'node:vm';

const source = readFileSync(new URL('./canvas.js', import.meta.url), 'utf8');
function extract(name) {
  const start = source.search(new RegExp(`(?:async )?function ${name}\\(`));
  assert.ok(start >= 0);
  const line = source.slice(start, source.indexOf('\n', start) + 1);
  if (line.split('{').length === line.split('}').length) return line;
  return source.slice(start, source.indexOf('\n}\n', start) + 3);
}

const first = { topic: '/s10_pro/state/odom', format: 'state/odom' };
const second = { topic: '/s10_pro/state/odometry', format: 'data/json' };

async function preview(info, { cached = [], ports = [], toolName = 'odom' } = {}) {
  const outPorts = ports.map(port => ({ dataset: { ...port } }));
  const el = { querySelectorAll: () => outPorts };
  const card = { id: 'sensor-2', toolName, el, topicOut: cached };
  const requests = [], opened = [], toasts = [], warnings = [];
  const original = JSON.stringify([info, cached, outPorts]);
  const savedTopics = cached.map(port => port.topic);
  const portTopics = outPorts.map(port => port.dataset.topic);
  const open = runInNewContext(
    extract('_parseMcpCallResult') + extract('_openTopicDetailFor') + '\n_openTopicDetailFor',
    {
      _cards: [card], _allMcps: [], _inputTopicsFor: () => [], inputArgs: () => ({}),
      console: { warn: (...args) => warnings.push(args) },
      showTopicDetail: (...args) => opened.push(args),
      _showToast: text => toasts.push(text),
      fetch: async (url, init) => {
        requests.push([url, JSON.parse(init.body)]);
        if (!info) throw new Error('info unavailable');
        return { json: async () => ({ code: 200, data: info }) };
      },
    },
  );
  await open(el, 'robot', cached);
  assert.deepEqual(requests, [['/api/mcp/robot/call', {
    tool: toolName, arguments: { action: 'info', instance_id: 'sensor-2' },
  }]]);
  assert.equal(warnings.length, info ? 0 : 1);
  if (!info) assert.equal(warnings[0][1].message, 'info unavailable');
  assert.equal(card.topicOut, cached);
  assert.deepEqual(card.topicOut.map(port => port.topic), savedTopics);
  assert.deepEqual(outPorts.map(port => port.dataset.topic), portTopics);
  assert.equal(JSON.stringify([info, cached, outPorts]), original);
  assert.equal(opened.length + toasts.length, 1);
  return opened[0];
}

test('preview uses the declared live topic and its format without rewiring port zero', async () => {
  const info = { topic_out: [first, second], preview_topic: second.topic };
  assert.deepEqual(await preview(info, { cached: [first, second], ports: [first, second] }),
    [second.topic, second.format, 'robot']);
  assert.deepEqual(await preview([{ text: JSON.stringify(info) }]),
    [second.topic, second.format, 'robot']);
});

test('ordinary cards and invalid or stale hints keep the first resolved live output', async () => {
  const camera = { topic: '/front', format: 'image/jpeg' };
  const outputs = [null, { format: 'image/jpeg' }, camera, { topic: '/rear' }];
  for (const hint of [undefined, null, '', ' ', 1, {}, '/unrelated', ' /rear ', second.topic]) {
    const info = { topic_out: outputs, preview_topic: hint };
    assert.deepEqual(await preview(info, { toolName: 'camera', cached: [second] }),
      [camera.topic, camera.format, 'robot']);
  }
});

test('failed or unresolved info retains port and cache fallback, never opening the hint alone', async () => {
  const info = { topic_out: [{ format: 'audio/pcm-16k' }], preview_topic: '/other' };
  assert.deepEqual(await preview(null, { ports: [first], cached: [second] }),
    [first.topic, first.format, 'robot']);
  assert.deepEqual(await preview(info, { cached: [first] }), [first.topic, first.format, 'robot']);
  assert.equal(await preview(info), undefined);
});
