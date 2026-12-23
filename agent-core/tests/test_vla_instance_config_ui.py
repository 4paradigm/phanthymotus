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
    'mixed', 'mixed-dynamic', 'mixed-depth', 'depth-first', 'single', 'manual', 'duplicate',
    'probe', 'probe-clean', 'probe-error', 'late-probe', 'clear-cloud-model', 'budget-update', 'budget-clamp',
    'recorder-tap', 'recorder-offline', 'recorder-active', 'stale-error', 'probe-failed',
    'tap-passive', 'tap-output', 'tap-outgoing', 'tap-control', 'tap-no-wildcard',
    'port-only', 'port-and-calibration', 'port-null', 'port-schema', 'port-topic', 'port-format', 'port-id',
    'port-duplicate-calibration', 'port-bad-calibration',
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
    this.tag = tag; this.tagName = tag.toUpperCase();
    this.children = []; this.events = {}; this.dataset = {}; this.style = {};
    this.value = ''; this.textContent = ''; this.classes = new Set();
    this.classList = {add: k => this.classes.add(k), remove: k => this.classes.delete(k),
                      contains: k => this.classes.has(k)};
  }
  get firstChild() { return this.children[0]; }
  get className() { return [...this.classes].join(' '); }
  set className(value) { this.classes = new Set(value.split(/\s+/).filter(Boolean)); }
  get value() { return this._value; }
  set value(value) { this._value = String(value); }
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
  matches(selector) {
    if (selector === '[data-key]') return !!this.dataset.key;
    if (selector.startsWith('.')) return this.classList.contains(selector.slice(1));
    return this.tag === selector;
  }
  closest(selector) { return this.matches(selector) ? this : this.parentNode?.closest(selector) || null; }
  querySelectorAll(selector) { return this.children.flatMap(c => c.all()).filter(e => e.matches(selector)); }
  querySelector(selector) { return this.querySelectorAll(selector)[0] || null; }
  all() { return [this, ...this.children.flatMap(c => c.all())]; }
  addEventListener(type, fn) { (this.events[type] ||= []).push(fn); }
  removeEventListener(type, fn) { this.events[type] = (this.events[type] || []).filter(handler => handler !== fn); }
  async fire(type) {
    if (type === 'click' && this.disabled) return;
    for (const fn of this.events[type] || []) await fn({type, target: this, preventDefault() {}});
  }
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
const deferred = () => {
  let resolve; const promise = new Promise(r => resolve = r); return {promise, resolve};
};
const pending = deferred(), pendingPut = deferred();
const flush = () => new Promise(r => setImmediate(r));
const probeScenario = ['probe', 'probe-clean', 'probe-error', 'late-probe'].includes(scenario);
const clearCloudScenario = scenario === 'clear-cloud-model';
const budgetScenario = ['budget-update', 'budget-clamp'].includes(scenario);
const depth = ['mixed-depth', 'depth-first'].includes(scenario);
const card = (id, mcpId, toolName) => ({id, mcpId, toolName});
const edge = (fromCardId, toCardId, fromPortIdx, toPortIdx, format) => (
  {fromCardId, toCardId, fromPortIdx, toPortIdx, format, fromTopic: '/stale'});
const camera = {topic_out: [{format: 'image/jpeg', topic: '/wrong'}, {format: 'image/jpeg', topic: '/actual'},
                           {format: 'image/png', topic: '/png'}, {format: 'image/depth-zlib', topic: '/depth'}], camera_info: [
  {schema: 'motus.camera/1', topic: '/wrong', id: 'wrong'},
  {schema: 'motus.camera/1', topic: '/actual', id: depth ? 'rig/rgb' : 'opaque<id>&'},
  {schema: 'motus.camera/1', topic: '/png', id: 'png-camera'},
  {schema: 'motus.camera/1', topic: '/depth', id: 'rig/depth', format: 'image/depth-zlib'},
]};
const budget = {schema: 'motus.sync_chunk/1', ready_topic: '/servo/ready', receipt_topic: '/servo/terminal',
                max_infer_wait_ms: 5000, max_state_drift: [.03], max_exec_steps: 6, chunk_deadline_ms: 15000};
if (scenario === 'malformed') budget.max_state_drift = ['0.03'];
const oldBudget = {max_infer_wait_ms: 4000, max_state_drift: [.04], max_exec_steps: 20, chunk_deadline_ms: 15000};
const newBudget = {max_infer_wait_ms: 6000, max_state_drift: [.02], max_exec_steps: 50, chunk_deadline_ms: 45000};
if (budgetScenario) Object.assign(budget, newBudget);
const layout = {cards: [card('v', 'actu', 'vla'), card('c', 'driver', 'camera'), card('s', 'driver', 'servo')],
  connections: [edge('c', 'v', 1, 0, 'image/jpeg'), edge('c', 'v', 1, 0, 'image/jpeg'),
                edge('c', 'v', 0, 1, 'image/jpeg'), edge('c', 'v', 2, 0, 'image/jpeg'),
                edge('v', 's', 0, 0, 'control/joint')]};
if (scenario.startsWith('port-')) {
  const meta = {schema: 'motus.camera/1', topic: '/actual', id: 'camera_left'};
  layout.cards[1].topicOut = [null, {...camera.topic_out[1], camera_info: {...meta, id: 'stale'}}];
  camera.camera_info[1].id = 'limx/tron2/left_wrist';
  if (scenario === 'port-only') delete camera.camera_info;
  if (scenario === 'port-and-calibration') meta.format = 'image/jpeg';
  if (scenario === 'port-duplicate-calibration') camera.camera_info.push(camera.camera_info[1]);
  if (scenario === 'port-bad-calibration') camera.camera_info[1].format = null;
  if (scenario === 'port-schema') meta.schema = 'motus.camera/2';
  if (scenario === 'port-topic') meta.topic = '/wrong';
  if (scenario === 'port-format') meta.format = 'image/png';
  if (scenario === 'port-id') meta.id = 'camera\u200bleft';
  camera.topic_out[1].camera_info = scenario === 'port-null' ? null : meta;
}
if (scenario === 'ambiguous') layout.connections.push(edge('v', 'missing', 0, 0, 'control/joint'));
if (scenario.startsWith('recorder-') || scenario.startsWith('tap-')) {
  const tap = {...card('r', 'perc', scenario.startsWith('tap-') ? 'audit_sink' : 'recorder'),
               topicIn: [{format: '*'}], topicOut: []};
  if (scenario === 'tap-output') tap.topicOut.push({format: 'data/json'});
  if (scenario === 'tap-outgoing') layout.connections.push(edge('r', 'c', 0, 0, 'data/json'));
  if (scenario === 'tap-control') tap.topicIn.push({format: 'control/joint'});
  if (scenario === 'tap-no-wildcard') tap.topicIn = [{format: 'data/json'}];
  layout.cards.push(tap);
  layout.connections.push(edge('v', 'r', 0, 0, 'control/joint'));
}
const mixed = ['mixed', 'mixed-dynamic', 'duplicate'].includes(scenario) || depth;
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
const writes = [], reads = [], alerts = [];
const rpc = payload => ({ok: true, json: async () => payload});
const reply = data => rpc({code: 200, data: [{type: 'text', text: JSON.stringify(data)}]});
const keys = scenario === 'manual' ? [] : scenario === 'single' ? ['top_rgb'] : depth
  ? ['top_rgb', 'wrist_rgb', 'top_depth', 'wrist_depth'] : ['top_rgb', 'wrist_rgb'];
const formats = Object.fromEntries(keys.map(key => [key,
  key.endsWith('_depth') ? 'image/depth-zlib' : 'image/jpeg']));
const secret = 'fake-sensitive-probe-value';
globalThis.alert = text => alerts.push(text);
globalThis.fetch = async (url, opt) => {
  if (opt?.method === 'PUT') {
    writes.push([url, JSON.parse(opt.body)]);
    if (probeScenario) await pendingPut.promise;
    return scenario === 'probe-error' ? rpc({code: 400, message: secret}) : rpc({code: 200});
  }
  if (url === '/api/canvas/layout') return rpc({code: 200, data: layout});
  const {tool, arguments: args, replay_config} = JSON.parse(opt.body);
  reads.push([tool, args, replay_config]);
  assert.equal(args.action, 'info', 'the browser must not replay config itself');
  if (tool === 'vla') {
    if (args.refresh) assert(probeScenario);
    if (!probeScenario) await pending.promise;
    if (scenario === 'unknown') return rpc({code: 200, data: 'unknown'});
    const camera_keys = args.refresh ? ['fresh_rgb'] : keys;
    const base = {capabilities: {camera_keys, camera_formats: formats, control_hz: args.refresh ? 19 : 14}};
    if (scenario === 'stale-error') return reply({...base, state: 'idle', error: 'previous start failed'});
    if (scenario === 'probe-failed') return reply({...base, state: 'idle', probe_error: 'model capability probe failed'});
    return reply(base);
  }
  await pending.promise;
  if (scenario === 'unknown') return rpc({code: 200, data: 'unknown'});
  if (tool === 'servo') return reply({control_interface: {
    control_interface: 'motus.control/1', mode: 'joint_position', dof: 1, sync_chunk: budget,
  }});
  if (tool === 'recorder' || tool === 'audit_sink') {
    if (scenario === 'recorder-offline') return rpc({code: 500, message: 'offline'});
    if (scenario === 'recorder-active') return reply({state: 'idle', control_interface: {control_interface: 'motus.control/1'}});
    return reply({state: 'idle', topic_out: []});
  }
  if (tool === 'camera') return reply(camera);
  assert.fail(tool);
};
const source = readFileSync(dir + '/sidebar.js', 'utf8').replace(/^import .*;$/gm, '');
const options = readFileSync(dir + '/config-options.js', 'utf8');
const configScope = readFileSync(dir + '/config-scope.js', 'utf8');
const instanceNote = readFileSync(dir + '/instance-note.js', 'utf8');
const scope = 'instance';
const schema = {properties: {execution_mode: {type: 'string', scope, enum: ['continuous', 'sync_chunk'], default: 'continuous'},
  camera_map: {type: 'object', scope, default:{}}, sync_chunk: {type:'object', scope},
  rate_hz: {type: 'number', scope}}};
if (probeScenario || clearCloudScenario) Object.assign(schema.properties, {
  provider: {type: 'string', enum: ['vla_cloud', 'mock']}, endpoint: {type: 'string'},
  api_key: {type: 'string', format: 'password'}, cloud_model_name: {type: 'string'}, timeout_ms: {type: 'integer'},
});
const src = [options, configScope, instanceNote, source].join('\n') + '\nexport function seed(value, shared) {_toolConfigs = {"actu:vla:v":value, "actu:vla":shared};}' +
  '\nconst isProjectRunning = () => false, ensureEdit = async () => true, isDisplayOnly = () => false;' +
  '\n//# sourceURL=sidebar-modal-under-test.js';
const modal = await import('data:text/javascript;base64,' + Buffer.from(src).toString('base64'));
const saved = {execution_mode: 'continuous', camera_map: {'/existing': {camera_id:'saved', role:'side', cam_key:'side'} }};
if (scenario === 'saved') {
  saved.sync_chunk = {max_exec_steps: 12, exec_steps: 11, extension: 'preserve'};
  saved.camera_map['/actual'] = {camera_id: 'opaque<id>&', role: 'custom', cam_key: 'manual_rgb'};
}
if (scenario === 'empty' || scenario === 'hidden') saved.sync_chunk = {};
if (budgetScenario) saved.sync_chunk = {
  ...oldBudget, exec_steps: scenario === 'budget-clamp' ? 55 : 12, extension: 'preserve',
};
const shared = {provider: 'vla_cloud', endpoint: 'http://old.invalid', api_key: 'old-fake-key',
                cloud_model_name: 'old-model', timeout_ms: 900};
modal.seed(saved, shared);
await modal.openInstanceConfigModal('actu', 'vla', 'v', schema, '');
const body = ids['tool-config-body'];
const field = key => body.all().find(e => e.dataset.key === key);
const mode = field('execution_mode'), sync = field('sync_chunk'), map = field('camera_map');
const wrapper = sync.closest('.vla-config-card');
assert.equal(wrapper.hidden, true);
if (scenario !== 'saved') { mode.value = 'sync_chunk'; await mode.fire('change'); assert.equal(wrapper.hidden, false); }
if (scenario === 'edited') { sync.value = '{"max_exec_steps": 3,"exec_steps":2}'; await sync.fire('input'); }
if (scenario === 'closed') await ids['tool-config-close'].fire('click');
if (scenario !== 'late-probe') pending.resolve();
await flush();
const selectFor = topic => body.all().find(e => e.dataset.cameraTopic === topic);
const choose = async (topic, value) => {
  const select = selectFor(topic);
  assert.equal(select.tag, 'select');
  assert(select.querySelectorAll('option').some(option => option.value === value));
  select.value = value;
  await select.fire('change');
};
if (scenario.startsWith('port-')) {
  const label = body.querySelector('.vla-cam-id').textContent;
  if (scenario === 'port-only' || scenario === 'port-and-calibration') {
    assert.equal(label, '相机 ID：camera_left');
    await choose('/actual', 'top_rgb');
    assert.equal(JSON.parse(map.value)['/actual'].camera_id, 'camera_left');
  } else {
    assert.equal(label, '未核实相机 ID');
    assert.equal(selectFor('/actual'), undefined);
    assert.deepEqual(JSON.parse(map.value), saved.camera_map);
  }
} else if (scenario === 'closed') { assert.equal(sync.value, ''); assert.equal(writes.length, 0); }
else if (clearCloudScenario) {
  await flush();
  field('cloud_model_name').value = '';
  await field('cloud_model_name').fire('input');
  await ids['tool-config-save'].fire('click');
  assert.deepEqual(writes, [
    ['/api/canvas/tool-config/actu/vla/v', {execution_mode: 'sync_chunk', camera_map: saved.camera_map, sync_chunk: JSON.parse(sync.value)}],
    ['/api/canvas/tool-config/actu/vla', {...shared, cloud_model_name: ''}],
  ]);
}
else if (probeScenario) {
  const button = body.querySelectorAll('.vla-probe-btn').find(e => e.textContent === '探测模型');
  if (scenario === 'late-probe') pending.resolve();
  await flush();
  assert.equal(selectFor('/actual').value, '');
  const vlaActions = () => reads.filter(([tool]) => tool === 'vla').map(([, args]) => args);
  const actions = () => vlaActions().map(a => [a.action, a.probe, a.refresh]);
  const initial = ['info', true, undefined];
  assert.deepEqual(actions(), [initial]);
  if (scenario === 'probe-clean') {
    await button.fire('click');
    assert.deepEqual(writes, []);
  } else {
    field('cloud_model_name').value = 'new-model';
    await field('cloud_model_name').fire('input');
    const probe = button.fire('click');
    await flush();
    assert.deepEqual(writes, [['/api/canvas/tool-config/actu/vla', {...shared, cloud_model_name: 'new-model'}]]);
    assert.deepEqual(actions(), [initial], 'a pending PUT must not refresh');
    if (scenario === 'late-probe') await ids['tool-config-close'].fire('click');
    pendingPut.resolve();
    await probe;
  }
  await flush();
  if (scenario === 'probe' || scenario === 'probe-clean') {
    assert.deepEqual(actions(), [initial, ['info', true, true]]);
    for (const tool of ['vla', 'camera', 'servo']) {
      assert.equal(reads.filter(([name]) => name === tool).length, 2);
    }
    assert.equal(field('rate_hz').value, '');
    assert.equal(field('rate_hz').placeholder, '19');
    assert.equal(selectFor('/actual').value, 'fresh_rgb');
  } else {
    assert.deepEqual(actions(), [initial]);
    if (scenario === 'probe-error') {
      assert(body.querySelectorAll('.vla-status-pill').some(e => e.dataset.state === 'error'));
    }
    assert(!JSON.stringify([...body.all().map(e => [e.textContent, e.title]), ...alerts]).includes(secret));
  }
} else {
  const rows = body.querySelectorAll('.vla-cam-row');
  assert.equal(rows.length, scenario === 'unknown' ? 0 : mixed ? 2 : 1);
  assert.deepEqual(reads.filter(([tool]) => tool === 'vla').map(([, args]) => args.probe), [true]);
  const optionValues = select => select.querySelectorAll('option').map(e => e.value);
  const put = ids['tool-config-save'];
  if (scenario !== 'unknown') {
    const rgb = selectFor('/actual');
    assert.equal(rows[0].querySelectorAll('button').length, 0);
    if (scenario === 'manual' || scenario === 'probe-failed') {
      assert.equal(rgb.tag, 'input');
      assert.equal(rgb.placeholder, '输入模型键，如 top_rgb');
    } else {
      assert.equal(rgb.tag, 'select');
      assert.equal(rgb.firstChild.textContent, '-- 请选择模型相机键 --');
      assert.equal(rows[0].querySelectorAll('input').length, 0);
    }
    assert.equal(rows[0].querySelector('.vla-fmt-pill').dataset.format, 'image/jpeg');
    assert.equal(field('rate_hz').value, '');
    assert.equal(field('rate_hz').placeholder, scenario === 'probe-failed' ? '' : '14');
  }
  if (scenario === 'prefill') {
    assert(rows[0].querySelector('.vla-cam-id').textContent.includes('opaque<id>&'));
    await choose('/actual', 'top_rgb');
    assert.deepEqual(JSON.parse(map.value), {...saved.camera_map,
      '/actual': {camera_id: 'opaque<id>&', role: 'top', cam_key: 'top_rgb'}});
    await choose('/actual', '');
    assert.deepEqual(JSON.parse(map.value), saved.camera_map);
    await choose('/actual', 'top_rgb');
    const steps = wrapper.all().find(e => e.type === 'number');
    assert.equal(steps.min, '1'); assert.equal(steps.max, '6'); assert.equal(steps.value, '6');
    steps.value = '7'; await steps.fire('input');
    await put.fire('click'); assert.equal(writes.length, 0);
    steps.value = '4'; await steps.fire('input');
    const {schema: unused, ready_topic, receipt_topic, ...limits} = budget;
    assert.deepEqual(JSON.parse(sync.value), {...limits, exec_steps: 4});
  } else if (mixed) {
    const other = depth ? '/depth' : '/png';
    assert.deepEqual(rows.map(r => r.querySelector('.vla-cam-topic').textContent).sort(), ['/actual', other]);
    assert.equal(rows.find(r => r.querySelector('.vla-cam-topic').textContent === other)
      .querySelector('.vla-fmt-pill').dataset.format, depth ? 'image/depth-zlib' : 'image/png');
    assert.deepEqual(optionValues(selectFor('/actual')), ['', 'top_rgb', 'wrist_rgb']);
    if (depth) {
      assert.deepEqual(optionValues(selectFor('/depth')), ['', 'top_depth', 'wrist_depth']);
      assert.equal(selectFor('/actual').value, ''); assert.equal(selectFor('/depth').value, '');
      if (scenario === 'depth-first') await choose('/depth', 'top_depth');
      else await choose('/actual', 'top_rgb');
      assert.equal(selectFor('/actual').value, 'top_rgb');
      assert.equal(selectFor('/depth').value, 'top_depth');
    } else {
      assert.deepEqual(optionValues(selectFor('/png')), ['', 'top_rgb', 'wrist_rgb']);
      await choose('/actual', 'top_rgb');
      await choose('/png', 'wrist_rgb');
    }
    const expected = {...saved.camera_map,
      '/actual': {camera_id: depth ? 'rig/rgb' : 'opaque<id>&', role: 'top', cam_key: 'top_rgb'},
      [other]: depth ? {camera_id: 'rig/depth', role: 'top_depth', cam_key: 'top_depth'}
                     : {camera_id: 'png-camera', role: 'wrist', cam_key: 'wrist_rgb'},
    };
    assert.deepEqual(JSON.parse(map.value), expected);
    if (scenario === 'duplicate') {
      map.value = JSON.stringify({...expected, '/png': {...expected['/png'], cam_key: 'top_rgb'}});
      await map.fire('input');
      assert(body.querySelectorAll('.vla-cam-err').some(e => !e.hidden && e.textContent));
      await put.fire('click');
      assert.equal(writes.length, 0);
      assert.equal(JSON.parse(map.value)['/png'].cam_key, 'top_rgb');
      await choose('/png', 'wrist_rgb');
      assert.equal(JSON.parse(map.value)['/png'].cam_key, 'wrist_rgb');
    }
  } else if (scenario === 'manual') {
    const control = selectFor('/actual');
    control.value = 'manual_rgb'; await control.fire('input');
    assert.deepEqual(JSON.parse(map.value), {...saved.camera_map,
      '/actual': {camera_id: 'opaque<id>&', role: 'manual', cam_key: 'manual_rgb'}});
  } else if (scenario === 'single') {
    assert.equal(selectFor('/actual').value, 'top_rgb');
    assert.deepEqual(JSON.parse(map.value), {...saved.camera_map,
      '/actual': {camera_id: 'opaque<id>&', role: 'top', cam_key: 'top_rgb'}});
  } else if (budgetScenario) {
    const status = wrapper.querySelector('.vla-status-pill');
    const button = wrapper.querySelector('.vla-probe-btn');
    const steps = wrapper.all().find(e => e.type === 'number');
    assert.equal(status.dataset.state, 'dirty');
    assert.equal(status.textContent, '驱动预算已更新（上限 50 步）');
    assert.equal(button.textContent, '同步驱动预算');
    assert.equal(button.hidden, false);
    assert.deepEqual(JSON.parse(sync.value), saved.sync_chunk);
    assert.deepEqual(writes, []);
    await button.fire('click');
    const execSteps = Math.min(50, saved.sync_chunk.exec_steps);
    assert.deepEqual(JSON.parse(sync.value), {...saved.sync_chunk, ...newBudget, exec_steps: execSteps});
    assert.equal(String(steps.max), '50');
    assert.equal(String(steps.value), String(execSteps));
    assert.equal(status.dataset.state, 'ready');
    assert.equal(status.textContent, '已核实 Servo 同步预算');
    assert.equal(button.hidden, true);
    assert.deepEqual(writes, []);
  } else if (scenario === 'saved') {
    assert.deepEqual(JSON.parse(sync.value), saved.sync_chunk);
    assert.equal(selectFor('/actual').value, 'manual_rgb');
    assert(optionValues(selectFor('/actual')).includes('manual_rgb'));
    assert.deepEqual(JSON.parse(map.value), saved.camera_map);
  } else if (['empty', 'hidden', 'recorder-tap', 'tap-passive', 'stale-error', 'probe-failed'].includes(scenario)) {
    assert.equal(JSON.parse(sync.value).exec_steps, 6);
    if (scenario === 'hidden') { mode.value = 'continuous'; await mode.fire('change'); }
    if (scenario === 'stale-error') {
      const camPill = map.closest('.vla-config-card').querySelector('.vla-status-pill');
      assert.equal(camPill.dataset.state, 'ready');
      assert.equal(camPill.textContent, '已探测 2 路模型键');
      assert.deepEqual(optionValues(selectFor('/actual')), ['', 'top_rgb', 'wrist_rgb']);
    }
    if (scenario === 'probe-failed') {
      const camPill = map.closest('.vla-config-card').querySelector('.vla-status-pill');
      assert.equal(camPill.dataset.state, 'error');
      assert.equal(camPill.textContent, '探测模型失败');
    }
  } else if (scenario === 'edited') {
    assert.deepEqual(JSON.parse(sync.value), {max_exec_steps: 3, exec_steps: 2});
  } else assert.equal(sync.value, '');
  if (scenario === 'ambiguous') assert(!reads.some(([tool]) => tool === 'servo'));
  assert.equal(reads.filter(([tool]) => tool === 'camera').length, 1);
  await put.fire('click');
  const payload = {execution_mode: mode.value, camera_map: JSON.parse(map.value)};
  if (scenario === 'hidden') payload.sync_chunk = {};
  else if (sync.value) payload.sync_chunk = JSON.parse(sync.value);
  assert.deepEqual(writes, [['/api/canvas/tool-config/actu/vla/v', payload]]);
}
assert(reads.length > 0);
for (const [, args, replay] of reads) {
  assert.equal(replay, true);
  assert.equal(args.action, 'info');
  for (const key of [...Object.keys(shared), 'replay_config']) assert(!(key in args));
}
"""


@pytest.mark.skipif(NODE is None, reason='Node is not installed')
@pytest.mark.parametrize('scenario', [
    'camera-idle-preview-and-role',
    'camera-running-no-stop',
    'camera-non-readonly-refused',
    'vla-tron2-exact-automatch',
    'vla-role-semantic-automatch-and-preview',
])
def test_camera_info_visual_ui(scenario):
    result = subprocess.run(
        [NODE, '--input-type=module', '-', scenario, str(WEB_JS)],
        input=CAMERA_VISUAL_SCRIPT, text=True, capture_output=True, timeout=10,
    )
    assert result.returncode == 0, result.stderr


CAMERA_VISUAL_SCRIPT = r"""
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
const [scenario, dir] = process.argv.slice(2);

class Element {
  constructor(tag) {
    this.tag = tag; this.tagName = tag.toUpperCase();
    this.children = []; this.events = {}; this.dataset = {}; this.style = {};
    this.value = ''; this.textContent = ''; this.classes = new Set();
    this.classList = {
      add: k => this.classes.add(k),
      remove: k => this.classes.delete(k),
      contains: k => this.classes.has(k),
    };
  }
  get firstChild() { return this.children[0]; }
  get className() { return [...this.classes].join(' '); }
  set className(value) { this.classes = new Set(value.split(/\s+/).filter(Boolean)); }
  get value() { return this._value; }
  set value(value) { this._value = String(value); }
  set innerHTML(value) { this.replaceChildren(); }
  append(...nodes) { for (const node of nodes) this.appendChild(node); }
  appendChild(node) { this.children.push(node); node.parentNode = this; }
  replaceChildren() { this.children = []; }
  replaceChild(node, old) {
    this.children[this.children.indexOf(old)] = node; node.parentNode = this;
    if (old.id) { node.id = old.id; ids[old.id] = node; }
  }
  cloneNode() { return new Element(this.tag); }
  contains(node) { return node === this || this.children.some(c => c.contains(node)); }
  matches(selector) {
    if (selector === '[data-key]') return !!this.dataset.key;
    if (selector.startsWith('.')) return this.classList.contains(selector.slice(1));
    return this.tag === selector;
  }
  closest(selector) { return this.matches(selector) ? this : this.parentNode?.closest(selector) || null; }
  querySelectorAll(selector) { return this.children.flatMap(c => c.all()).filter(e => e.matches(selector)); }
  querySelector(selector) { return this.querySelectorAll(selector)[0] || null; }
  all() { return [this, ...this.children.flatMap(c => c.all())]; }
  addEventListener(type, fn) { (this.events[type] ||= []).push(fn); }
  removeEventListener(type, fn) { this.events[type] = (this.events[type] || []).filter(h => h !== fn); }
  async fire(type) {
    if (type === 'click' && this.disabled) return;
    for (const fn of this.events[type] || []) await fn({type, target: this, preventDefault() {}});
  }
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
globalThis.location = {protocol: 'https:', host: 'robot.local:15678'};
const createdSockets = [], revokedUrls = [];
let blobSeq = 0;
globalThis.URL.createObjectURL = () => `blob:test-${++blobSeq}`;
globalThis.URL.revokeObjectURL = url => revokedUrls.push(url);
globalThis.WebSocket = class FakeWS {
  constructor(url) { this.url = url; this.closed = false; createdSockets.push(this); }
  close() { this.closed = true; this.onclose?.(); }
};
const flush = () => new Promise(r => setImmediate(r));
const rpc = payload => ({ok: true, json: async () => payload});
const reply = data => rpc({code: 200, data: [{type: 'text', text: JSON.stringify(data)}]});

const source = readFileSync(dir + '/sidebar.js', 'utf8').replace(/^import .*;$/gm, '');
const options = readFileSync(dir + '/config-options.js', 'utf8');
const configScope = readFileSync(dir + '/config-scope.js', 'utf8');
const instanceNote = readFileSync(dir + '/instance-note.js', 'utf8');
const src = [options, configScope, instanceNote, source].join('\n')
  + '\nexport function seed(configs, mcps) {_toolConfigs = configs; _sidebarMcps = mcps;}'
  + '\nconst isProjectRunning = () => false, ensureEdit = async () => true, isDisplayOnly = () => false;';
const modal = await import('data:text/javascript;base64,' + Buffer.from(src).toString('base64'));

const calls = [], registers = [], writes = [];
globalThis.alert = msg => { throw new Error('unexpected alert: ' + msg); };

if (scenario.startsWith('camera-')) {
  const camSchema = {
    properties: {
      camera_role: {
        type: 'string', scope: 'instance', title: '相机视角', default: 'head',
        oneOf: [
          {const: 'head', title: '头部 (head)'},
          {const: 'left_wrist', title: '左手腕 (left_wrist)'},
          {const: 'right_wrist', title: '右手腕 (right_wrist)'},
          {const: 'external', title: '外装 (external)'},
        ],
      },
      camera_id: {type: 'string', scope: 'instance', title: '相机标识', default: 'camera'},
    },
  };
  const camActive = scenario === 'camera-running-no-stop';
  const camReadOnly = scenario !== 'camera-non-readonly-refused';
  globalThis.fetch = async (url, opt) => {
    if (opt?.method === 'PUT') { writes.push([url, JSON.parse(opt.body)]); return rpc({code: 200}); }
    if (url === '/api/topics/register') { registers.push(JSON.parse(opt.body)); return rpc({code: 200}); }
    const {tool, arguments: args} = JSON.parse(opt.body);
    calls.push([tool, args.action]);
    if (args.action === 'info') {
      return reply({
        state: camActive ? 'running' : 'idle', active: camActive, read_only: camReadOnly,
        topic_out: [{topic: '/limx_tron2/camera', format: 'image/jpeg'}],
      });
    }
    if (args.action === 'start') {
      return reply({state: 'running', active: true, read_only: true,
        topic_out: [{topic: '/limx_tron2/camera', format: 'image/jpeg'}]});
    }
    if (args.action === 'stop') return reply({state: 'idle', active: false, read_only: true});
    assert.fail('unexpected call ' + args.action);
  };
  modal.seed(
    {'tron2:camera:c1': {camera_role: 'head', camera_id: 'old_custom'}},
    [{id: 'tron2', tools: [{name: 'camera', type: 'sensor', topic_out: [{topic: '/limx_tron2/camera', format: 'image/jpeg'}]}]}],
  );
  await modal.openInstanceConfigModal('tron2', 'camera', 'c1', camSchema, 'TRON2 head camera');
  const body = ids['tool-config-body'];
  const pills = body.querySelectorAll('.cam-role-pill-btn');
  assert.equal(pills.length, 4);
  assert(pills[0].classList.contains('active'));
  await pills[1].fire('click');
  assert.equal(body.all().find(e => e.dataset.key === 'camera_role').value, 'left_wrist');
  assert(pills[1].classList.contains('active'));

  const previewBtn = body.querySelector('.cam-preview-toggle-btn');
  assert.equal(previewBtn.textContent, '开启画面预览');
  await previewBtn.fire('click');
  await flush();

  if (scenario === 'camera-non-readonly-refused') {
    assert.deepEqual(calls, [['camera', 'info']]);
    assert.equal(createdSockets.length, 0);
  } else {
    assert.equal(createdSockets.length, 1);
    assert.equal(createdSockets[0].url, 'wss://robot.local:15678/ws/bus/limx_tron2/camera');
    assert.equal(registers.length, 1);
    createdSockets[0].onmessage({data: new Uint8Array([0xff, 0xd8, 0xff, 0xd9]).buffer});
    const img = body.querySelector('.cam-preview-img');
    assert.equal(img.src, 'blob:test-1');
    assert.equal(img.hidden, false);

    // Clear camera_id to restore default and save -> must persist explicit empty string and stop preview camera.
    const idInput = body.all().find(e => e.dataset.key === 'camera_id');
    idInput.value = '';
    await ids['tool-config-save'].fire('click');
    await flush();
    assert.deepEqual(writes, [['/api/canvas/tool-config/tron2/camera/c1', {camera_role: 'left_wrist', camera_id: ''}]]);
    assert.equal(createdSockets[0].closed, true);
    assert.deepEqual(revokedUrls, ['blob:test-1']);
    if (scenario === 'camera-idle-preview-and-role') {
      assert.deepEqual(calls, [['camera', 'info'], ['camera', 'start'], ['camera', 'stop']]);
    } else {
      assert.deepEqual(calls, [['camera', 'info']]);
    }
  }
} else {
  const semantic = scenario === 'vla-role-semantic-automatch-and-preview';
  const modelKeys = semantic
    ? ['head_rgb', 'left_wrist_rgb', 'right_wrist_rgb']
    : ['camera', 'camera_left', 'camera_right'];
  const layout = {
    cards: [
      {id: 'v', mcpId: 'actu', toolName: 'vla'},
      {id: 'c_head', mcpId: 'tron2', toolName: 'camera'},
      {id: 'c_left', mcpId: 'tron2', toolName: 'camera_left'},
      {id: 'c_right', mcpId: 'tron2', toolName: 'camera_right'},
    ],
    connections: [
      {fromCardId: 'c_head', toCardId: 'v', fromPortIdx: 0, toPortIdx: 0, format: 'image/jpeg'},
      {fromCardId: 'c_left', toCardId: 'v', fromPortIdx: 0, toPortIdx: 0, format: 'image/jpeg'},
      {fromCardId: 'c_right', toCardId: 'v', fromPortIdx: 0, toPortIdx: 0, format: 'image/jpeg'},
    ],
  };
  const camPayloads = {
    camera: {
      state: 'idle', active: false, read_only: true,
      topic_out: [{topic: '/limx_tron2/camera', format: 'image/jpeg', camera_info: {
        schema: 'motus.camera/1', topic: '/limx_tron2/camera', format: 'image/jpeg',
        id: semantic ? 'limx/tron2/cam_a' : 'camera', vendor: {role: 'head'},
      }}],
    },
    camera_left: {
      state: 'idle', active: false, read_only: true,
      topic_out: [{topic: '/limx_tron2/camera_left', format: 'image/jpeg', camera_info: {
        schema: 'motus.camera/1', topic: '/limx_tron2/camera_left', format: 'image/jpeg',
        id: semantic ? 'limx/tron2/cam_b' : 'camera_left', vendor: {role: 'left_wrist'},
      }}],
    },
    camera_right: {
      state: 'idle', active: false, read_only: true,
      topic_out: [{topic: '/limx_tron2/camera_right', format: 'image/jpeg', camera_info: {
        schema: 'motus.camera/1', topic: '/limx_tron2/camera_right', format: 'image/jpeg',
        id: semantic ? 'limx/tron2/cam_c' : 'camera_right', vendor: {role: 'right_wrist'},
      }}],
    },
  };
  globalThis.fetch = async (url, opt) => {
    if (url === '/api/canvas/layout') return rpc({code: 200, data: layout});
    if (url === '/api/topics/register') { registers.push(JSON.parse(opt.body)); return rpc({code: 200}); }
    const {tool, arguments: args} = JSON.parse(opt.body);
    calls.push([tool, args.action]);
    if (tool === 'vla') {
      return reply({capabilities: {
        camera_keys: modelKeys,
        camera_formats: Object.fromEntries(modelKeys.map(k => [k, 'image/jpeg'])),
        control_hz: 15,
      }});
    }
    if (args.action === 'start') return reply({...camPayloads[tool], state: 'running', active: true});
    if (args.action === 'stop') return reply({...camPayloads[tool], state: 'idle', active: false});
    return reply(camPayloads[tool]);
  };
  const vlaSchema = {properties: {
    execution_mode: {type: 'string', scope: 'instance', enum: ['continuous', 'sync_chunk'], default: 'continuous'},
    camera_map: {type: 'object', scope: 'instance', default: {}},
  }};
  modal.seed({'actu:vla:v': {execution_mode: 'continuous', camera_map: {}}}, []);
  await modal.openInstanceConfigModal('actu', 'vla', 'v', vlaSchema, '');
  await flush();
  const body = ids['tool-config-body'];
  const mapVal = JSON.parse(body.all().find(e => e.dataset.key === 'camera_map').value);
  assert.deepEqual(mapVal, {
    '/limx_tron2/camera': {camera_id: semantic ? 'limx/tron2/cam_a' : 'camera', role: 'head', cam_key: modelKeys[0]},
    '/limx_tron2/camera_left': {camera_id: semantic ? 'limx/tron2/cam_b' : 'camera_left', role: 'left_wrist', cam_key: modelKeys[1]},
    '/limx_tron2/camera_right': {camera_id: semantic ? 'limx/tron2/cam_c' : 'camera_right', role: 'right_wrist', cam_key: modelKeys[2]},
  });
  const rolePills = body.querySelectorAll('.vla-role-pill').map(e => e.textContent);
  assert.deepEqual(rolePills, ['头部 (head)', '左手腕 (left_wrist)', '右手腕 (right_wrist)']);
  for (const row of body.querySelectorAll('.vla-cam-row')) {
    assert.equal(row.querySelectorAll('button').length, 0);
  }
  if (semantic) {
    const previewBtn = body.querySelector('.vla-preview-btn');
    assert.equal(previewBtn.hidden, false);
    await previewBtn.fire('click');
    await flush();
    assert.equal(createdSockets.length, 3);
    await ids['tool-config-close'].fire('click');
    await flush();
    assert(createdSockets.every(ws => ws.closed));
    assert.equal(calls.filter(([, act]) => act === 'start').length, 3);
    assert.equal(calls.filter(([, act]) => act === 'stop').length, 3);
  }
}
"""
