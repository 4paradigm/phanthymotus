"""Exercise the real VLA modal in Node with a small DOM and API doubles."""
from pathlib import Path
import shutil
import subprocess

import pytest


NODE = shutil.which('node')
WEB_JS = Path(__file__).resolve().parents[1] / 'web' / 'js'


@pytest.mark.skipif(NODE is None, reason='Node is not installed')
@pytest.mark.parametrize('scenario', [
    'prefill', 'edited', 'closed', 'ambiguous', 'saved', 'unknown', 'malformed', 'empty', 'hidden',
    'mixed', 'mixed-dynamic', 'mixed-depth',
])
def test_instance_preview_and_save(scenario):
    result = subprocess.run(
        [NODE, '--input-type=module', '-', scenario, str(WEB_JS)],
        input=SCRIPT, text=True, capture_output=True, timeout=10,
    )
    assert result.returncode == 0, result.stderr


SCRIPT = r"""
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
const [scenario, dir] = process.argv.slice(2);
class Element {
  constructor(tag) {
    this.tag = tag; this.children = []; this.events = {}; this.dataset = {}; this.style = {};
    this.value = ''; this.textContent = ''; this.classes = new Set();
    this.classList = {add: k => this.classes.add(k), remove: k => this.classes.delete(k),
                      contains: k => this.classes.has(k)};
  }
  get firstChild() { return this.children[0]; }
  get valueAsNumber() { return this.value === '' ? NaN : Number(this.value); }
  set innerHTML(value) { assert.equal(value, ''); this.replaceChildren(); }
  append(...nodes) { for (const node of nodes) this.appendChild(node); }
  appendChild(node) { this.children.push(node); node.parentNode = this; }
  replaceChildren() { this.children = []; }
  replaceChild(node, old) {
    this.children[this.children.indexOf(old)] = node; node.parentNode = this;
    if (old.id) { node.id = old.id; ids[old.id] = node; }
  }
  cloneNode() { return new Element(this.tag); }
  contains(node) { return node === this || this.children.some(c => c.contains(node)); }
  closest() { return null; }
  querySelectorAll(selector) { assert.equal(selector, '[data-key]'); return this.all().filter(e => e.dataset.key); }
  all() { return [this, ...this.children.flatMap(c => c.all())]; }
  addEventListener(type, fn) { (this.events[type] ||= []).push(fn); }
  async fire(type) { for (const fn of this.events[type] || []) await fn({type}); }
  dispatchEvent(event) { for (const fn of this.events[event.type] || []) fn(event); }
  setAttribute(k, v) { this[k] = v; }
  setCustomValidity(text) { this.error = text; }
  reportValidity() { return !this.error; }
}
const ids = {};
for (const id of ['overlay', 'title', 'body', 'save', 'close', 'cancel']) {
  const key = 'tool-config-' + id;
  const el = ids[key] = new Element('div'); el.id = key;
  new Element('div').append(el);
}
globalThis.document = {createElement: tag => new Element(tag), getElementById: id => ids[id]};
globalThis.CustomEvent ||= class extends Event { constructor(type, {detail}) { super(type); this.detail = detail; } };
const pending = Promise.withResolvers ? Promise.withResolvers() : (() => {
  let resolve; const promise = new Promise(r => resolve = r); return {promise, resolve};
})();
const card = (id, mcpId, toolName) => ({id, mcpId, toolName});
const edge = (fromCardId, toCardId, fromPortIdx, toPortIdx, format) => (
  {fromCardId, toCardId, fromPortIdx, toPortIdx, format, fromTopic: '/stale'});
const camera = {topic_out: [{format: 'image/jpeg', topic: '/wrong'}, {format: 'image/jpeg', topic: '/actual'},
                           {format: 'image/png', topic: '/png'}, {format: 'image/depth-zlib', topic: '/depth'}], camera_info: [
  {schema: 'motus.camera/1', topic: '/wrong', id: 'wrong'},
  {schema: 'motus.camera/1', topic: '/actual', id: scenario === 'mixed-depth' ? 'rig/rgb' : 'opaque<id>&'},
  {schema: 'motus.camera/1', topic: '/png', id: 'png-camera'},
  {schema: 'motus.camera/1', topic: '/depth', id: 'rig/depth', format: 'image/depth-zlib'},
]};
const budget = {schema: 'motus.sync_chunk/1', ready_topic: '/servo/ready', receipt_topic: '/servo/terminal',
                max_infer_wait_ms: 5000, max_state_drift: [.03], max_exec_steps: 6, chunk_deadline_ms: 15000};
if (scenario === 'malformed') budget.max_state_drift = ['0.03'];
const layout = {cards: [card('v', 'actu', 'vla'), card('c', 'driver', 'camera'), card('s', 'driver', 'servo')],
  connections: [edge('c', 'v', 1, 0, 'image/jpeg'), edge('c', 'v', 1, 0, 'image/jpeg'),
                edge('c', 'v', 0, 1, 'image/jpeg'), edge('c', 'v', 2, 0, 'image/jpeg'),
                edge('v', 's', 0, 0, 'control/joint')]};
if (scenario === 'ambiguous') layout.connections.push(edge('v', 'missing', 0, 0, 'control/joint'));
const depth = scenario === 'mixed-depth';
const mixed = scenario === 'mixed' || scenario === 'mixed-dynamic' || depth;
if (depth) layout.connections.push(edge('c', 'v', 3, 3, 'image/depth-zlib'));
else if (mixed) layout.connections.push(edge('c', 'v', 2, 2, 'image/png'));
if (scenario === 'mixed-dynamic') {
  layout.cards[0].topicIn = [
    {format: 'state/joint'}, {format: 'state/joint'}, {format: 'state/joint'},
    {format: 'image/jpeg'}, {format: 'image/png'},
  ];
  layout.connections.push(edge('c', 'v', 1, '3', 'image/jpeg'), edge('c', 'v', 2, '4', 'image/png'),
                          edge('c', 'v', 0, 0, 'image/jpeg')); // The legacy JPEG slot is no longer a camera input.
}
const writes = [], reads = [];
globalThis.alert = text => { throw new Error(text); };
globalThis.fetch = async (url, opt) => {
  if (opt?.method === 'PUT') { writes.push([url, JSON.parse(opt.body)]); return {ok: true}; }
  if (url === '/api/canvas/layout') return {ok: true, json: async () => ({code: 200, data: layout})};
  const {tool, arguments: args} = JSON.parse(opt.body);
  reads.push([tool, args]);
  assert.equal(args.action, 'info');
  const reply = tool === 'vla' ? {capabilities: {camera_keys: ['top_rgb', 'wrist_rgb']}}
    : tool === 'servo' ? {control_interface: {control_interface: 'motus.control/1', mode: 'joint_position', dof: 1, sync_chunk: budget}}
    : tool === 'camera' ? camera : assert.fail(tool);
  await pending.promise;
  return {ok: true, json: async () => ({code: 200, data: scenario === 'unknown' ? 'unknown' :
      [{type:'text', text: JSON.stringify(reply)}]})};
};
const source = readFileSync(dir + '/sidebar.js', 'utf8').replace(/^import .*;$/gm, '');
const options = readFileSync(dir + '/config-options.js', 'utf8');
const scope = 'instance';
const schema = {properties: {execution_mode: {type: 'string', scope, enum: ['continuous', 'sync_chunk'], default: 'continuous'},
  camera_map: {type: 'object', scope, default:{}}, sync_chunk: {type:'object', scope}}};
const src = options + '\n' + source + '\nexport function seed(value) {_toolConfigs = {"actu:vla:v":value};}' +
  '\nconst isProjectRunning = () => false, ensureEdit = async () => true, isDisplayOnly = () => false;';
const modal = await import('data:text/javascript;base64,' + Buffer.from(src).toString('base64'));
const saved = {execution_mode: 'continuous', camera_map: {'/existing': {camera_id:'saved', role:'side', cam_key:'side'} }};
if (scenario === 'saved') {
  saved.sync_chunk = {max_exec_steps: 12, exec_steps: 11, extension: 'preserve'};
  saved.camera_map['/actual'] = {camera_id: 'opaque<id>&', role: 'custom', cam_key: 'top_rgb'};
}
if (scenario === 'empty' || scenario === 'hidden') saved.sync_chunk = {};
modal.seed(saved);
await modal.openInstanceConfigModal('actu', 'vla', 'v', schema, '');
const body = ids['tool-config-body'];
const field = key => body.all().find(e => e.dataset.key === key);
const mode = field('execution_mode'), sync = field('sync_chunk'), map = field('camera_map');
const wrapper = sync.parentNode.parentNode;
assert.equal(wrapper.hidden, true);
if (scenario !== 'saved') { mode.value = 'sync_chunk'; await mode.fire('change'); assert.equal(wrapper.hidden, false); }
if (scenario === 'edited') { sync.value = '{"max_exec_steps": 3,"exec_steps":2}'; await sync.fire('input'); }
if (scenario === 'closed') await ids['tool-config-close'].fire('click');
pending.resolve();
await new Promise(r => setImmediate(r));
if (scenario === 'closed') { assert.equal(sync.value, ''); assert.equal(writes.length, 0); }
else {
  const rows = body.all().filter(e => e.tag === 'fieldset');
  assert.equal(rows.length, scenario === 'unknown' ? 0 : mixed ? 2 : 1);
  if (scenario === 'prefill') {
    assert(rows[0].all().some(e => e.textContent === '相机 ID：opaque<id>&'));
    const [key, role] = rows[0].all().filter(e => e.tag === 'input');
    key.value = 'top_rgb'; await key.fire('input'); assert.equal(role.value, 'top');
    await rows[0].all().find(e => e.tag === 'button').fire('click');
    assert.deepEqual(JSON.parse(map.value), {...saved.camera_map,
      '/actual': {camera_id: 'opaque<id>&', role: 'top', cam_key: 'top_rgb'}});
    const steps = wrapper.all().find(e => e.type === 'number');
    assert.equal(steps.min, '1'); assert.equal(steps.max, '6'); assert.equal(steps.value, '6');
    steps.value = '7'; await steps.fire('input');
    await ids['tool-config-save'].fire('click'); assert.equal(writes.length, 0);
    steps.value = '4'; await steps.fire('input');
    const {schema: unused, ready_topic, receipt_topic, ...limits} = budget;
    assert.deepEqual(JSON.parse(sync.value), {...limits, exec_steps: 4});
  } else if (mixed) {
    const byTopic = Object.fromEntries(rows.map(row => [row.firstChild.textContent, row]));
    const other = depth ? '/depth' : '/png';
    assert.deepEqual(Object.keys(byTopic).sort(), ['/actual', other]);
    for (const [topic, camKey] of [['/actual', 'top_rgb'], [other, depth ? 'top_depth' : 'wrist_rgb']]) {
      const row = byTopic[topic];
      const key = row.all().find(e => e.tag === 'input');
      key.value = camKey;
      await key.fire('input');
      await row.all().find(e => e.tag === 'button').fire('click');
    }
    assert.deepEqual(JSON.parse(map.value), {...saved.camera_map,
      '/actual': {camera_id: depth ? 'rig/rgb' : 'opaque<id>&', role: 'top', cam_key: 'top_rgb'},
      [other]: depth ? {camera_id: 'rig/depth', role: 'top_depth', cam_key: 'top_depth'}
                     : {camera_id: 'png-camera', role: 'wrist', cam_key: 'wrist_rgb'},
    });
  } else if (scenario === 'saved') {
    assert.deepEqual(JSON.parse(sync.value), saved.sync_chunk);
    const [key, role] = rows[0].all().filter(e => e.tag === 'input');
    assert.equal(role.value, 'custom');
    key.value = 'wrist_rgb'; await key.fire('input'); assert.equal(role.value, 'custom');
    assert.deepEqual(JSON.parse(map.value), saved.camera_map);
  } else if (scenario === 'empty' || scenario === 'hidden') {
    assert.equal(JSON.parse(sync.value).exec_steps, 6);
    if (scenario === 'hidden') { mode.value = 'continuous'; await mode.fire('change'); }
  }
  else if (scenario === 'edited') assert.deepEqual(JSON.parse(sync.value), {max_exec_steps: 3, exec_steps: 2});
  else assert.equal(sync.value, '');
  if (scenario === 'ambiguous') assert(!reads.some(([tool]) => tool === 'servo'));
  assert.equal(reads.filter(([tool]) => tool === 'camera').length, 1);
  await ids['tool-config-save'].fire('click');
  const payload = {execution_mode: mode.value, camera_map: JSON.parse(map.value)};
  if (scenario === 'hidden') payload.sync_chunk = {};
  else if (sync.value) payload.sync_chunk = JSON.parse(sync.value);
  assert.deepEqual(writes, [['/api/canvas/tool-config/actu/vla/v', payload]]);
}
"""
