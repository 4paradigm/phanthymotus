import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';
import { runInNewContext } from 'node:vm';

const source = readFileSync(new URL('./canvas.js', import.meta.url), 'utf8').replaceAll('\r\n', '\n');
// Exercise the real actuator click listener and the shared MCP execute path.
const listeners = [...source.matchAll(/const execBtn = el\.querySelector\('\.canvas-exec-btn'\);[\s\S]*?^    \}/gm)];
const actuatorListener = listeners.at(-1)?.[0];
assert.ok(actuatorListener);
const executeStart = source.indexOf('async function _executeCard(');
assert.ok(executeStart >= 0);
const execute = source.slice(executeStart, source.indexOf('\n}\n', executeStart) + 2);

for (const multiInstance of [true, false]) {
  test(`actuator execute ${multiInstance ? 'sends' : 'omits'} a canvas instance ID`, async () => {
    const id = 'card-vision-example';
    const mcpId = 'robot-mcp';
    const toolName = 'capture';
    const toolObj = { name: toolName, type: 'actuator', multiInstance };
    const button = { addEventListener: (_event, callback) => { button.click = callback; } };
    const el = {
      querySelector: () => button,
      querySelectorAll: selector => selector === '.canvas-field-input'
        ? [{ dataset: { key: 'action' }, type: 'text', value: 'record_video' }]
        : [],
    };
    const requests = [];
    runInNewContext(`${execute}\n${actuatorListener}`, {
      id, mcpId, toolName, toolObj, el,
      _allMcps: [{ id: mcpId, tools: [toolObj] }],
      _ensureEdit: async () => true,
      _logActivity() {}, _showResult() {}, _formatCallResult: () => '{}', _truncate: text => text,
      fetch: async (url, request) => {
        requests.push({ url, method: request.method, body: JSON.parse(request.body) });
        return { json: async () => ({ code: 200, data: [] }) };
      },
    });
    await button.click({ stopPropagation() {} });
    const args = multiInstance ? { action: 'record_video', instance_id: id } : { action: 'record_video' };
    assert.deepEqual(requests, [{
      url: '/api/mcp/robot-mcp/call', method: 'POST', body: { tool: toolName, arguments: args },
    }]);
  });
}
