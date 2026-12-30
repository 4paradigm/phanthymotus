import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';
import { runInNewContext } from 'node:vm';

const source = readFileSync(new URL('./canvas.js', import.meta.url), 'utf8');
const start = source.indexOf('async function _executeCard(');
const handler = source.slice(start, source.indexOf('\n}\n', start) + 2);

async function submit(action, confirmDisplay) {
  const fields = [
    { dataset: { key: 'action' }, value: action, closest: () => null },
    { dataset: { key: 'confirm' }, value: 'true', closest: () => ({ style: { display: confirmDisplay } }) },
  ];
  const card = {
    querySelector: () => ({}),
    querySelectorAll: selector => selector === '.canvas-field-input' ? fields : [],
  };
  let request;
  const execute = runInNewContext(handler + '\n_executeCard', {
    _allMcps: [], _logActivity() {}, _showResult() {},
    fetch: async (_, options) => {
      request = JSON.parse(options.body);
      return { json: async () => ({ code: 200, data: [] }) };
    },
    _formatCallResult: () => '', _truncate: text => text,
  });
  await execute(card, 'q1', 'joint_servo');
  return request.arguments;
}

test('a visible action confirmation is sent as a boolean', async () => {
  assert.deepEqual(await submit('draw_right_circle', ''), { action: 'draw_right_circle', confirm: true });
});

test('a hidden confirmation is not reused after switching actions', async () => {
  assert.deepEqual(await submit('preview_right_circle', 'none'), { action: 'preview_right_circle' });
});
