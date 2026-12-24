import test from 'node:test';
import assert from 'node:assert/strict';
import {
  esc,
  formatPct,
  formatSec,
  formatVersion,
  guardrailState,
  scorecardDelta,
  classifyDiffLine,
  readAuthToken,
  canStartFrontdesk,
  formatRunBadge,
} from './rsi.js';

test('esc prevents HTML injection', () => {
  assert.equal(esc('<script>"&\'</script>'), '&lt;script&gt;&quot;&amp;&#39;&lt;/script&gt;');
  assert.equal(esc(null), '');
});

test('formatPct and formatSec handle finite numbers and nulls', () => {
  assert.equal(formatPct(0.95), '95.0%');
  assert.equal(formatPct(null), '—');
  assert.equal(formatSec(12.34), '12.3 s');
  assert.equal(formatSec(undefined), '—');
});

test('formatVersion summarizes version maps cleanly', () => {
  assert.equal(formatVersion({ l3_solver: 'v1' }), 'l3_solver:v1');
  assert.equal(formatVersion({}), 'default');
  assert.equal(formatVersion(null), 'default');
});

test('guardrailState differentiates latch, pause, offline, ready, and running', () => {
  assert.equal(guardrailState({ hard_latch: true, safety_guard: true }).cls, 'rsi-pill--red');
  assert.ok(guardrailState({ hard_latch: true, safety_guard: true }).alert);
  assert.equal(guardrailState({ hard_latch: false, operator_paused: true, safety_guard: true }).cls, 'rsi-pill--yellow');
  assert.equal(guardrailState({ hard_latch: null, operator_paused: false, safety_guard: false }).cls, 'rsi-pill--muted');
  assert.equal(guardrailState({ hard_latch: false, operator_paused: false, safety_guard: true, running: false }).cls, 'rsi-pill--green');
});

test('scorecardDelta highlights promoted L3 solver improvement over baseline', () => {
  const v0 = { task_id: 'bottle', env: 'sim', mode: 'l3_solver', sr: 0.2 };
  const v1 = { task_id: 'bottle', env: 'sim', mode: 'l3_solver', sr: 0.95 };
  const vla = { task_id: 'bottle', env: 'sim', mode: 'vla', sr: 0.9 };
  assert.equal(scorecardDelta(v1, [v0, v1, vla]), '+75.0 pp vs 基线');
  assert.equal(scorecardDelta(v0, [v0, v1, vla]), null);
  assert.equal(scorecardDelta(vla, [v0, v1, vla]), null);
});

test('classifyDiffLine tags unified diff markers', () => {
  assert.equal(classifyDiffLine('diff --git a/x b/x'), 'diff-hunk');
  assert.equal(classifyDiffLine('@@ -1,2 +1,3 @@'), 'diff-hunk');
  assert.equal(classifyDiffLine('+added'), 'diff-add');
  assert.equal(classifyDiffLine('-removed'), 'diff-del');
  assert.equal(classifyDiffLine(' context'), 'diff-ctx');
});

test('readAuthToken prefers Canvas phanthy_access_token with legacy fallback', () => {
  const store = (map) => ({ getItem: (k) => map[k] ?? null });
  assert.equal(
    readAuthToken(store({ phanthy_access_token: 'CANVAS', phanthy_token: 'OLD' }), store({})),
    'CANVAS',
  );
  assert.equal(
    readAuthToken(store({}), store({ phanthy_access_token: 'SESSION' })),
    'SESSION',
  );
  assert.equal(
    readAuthToken(store({ phanthy_token: 'LEGACY' }), store({})),
    'LEGACY',
  );
  assert.equal(readAuthToken(store({}), store({})), '');
});

test('canStartFrontdesk enforces operator confirmation, guard health, and dual sandboxes', () => {
  const ready = {
    running: false,
    hard_latch: false,
    operator_paused: false,
    safety_guard: true,
    solver_runner: { control: true, perception: true },
  };
  assert.equal(canStartFrontdesk({ status: ready, dryRun: true, confirmOperator: false }).ok, true);
  assert.equal(canStartFrontdesk({ status: ready, dryRun: false, confirmOperator: false }).ok, false);
  assert.equal(canStartFrontdesk({ status: ready, dryRun: false, confirmOperator: true }).ok, true);
  assert.equal(canStartFrontdesk({ status: { ...ready, running: true }, dryRun: true, confirmOperator: true }).ok, false);
  assert.equal(canStartFrontdesk({ status: { ...ready, hard_latch: true }, dryRun: true, confirmOperator: true }).ok, false);
  assert.equal(canStartFrontdesk({ status: { ...ready, solver_runner: { control: true, perception: false } }, dryRun: true, confirmOperator: true }).ok, false);
});

test('formatRunBadge distinguishes dry-run, live, stopping, last error, and idle', () => {
  assert.equal(formatRunBadge({ mode: 'deliver_all', dry_run: true, stop_requested: false }, null).cls, 'rsi-pill--blue');
  assert.equal(formatRunBadge({ mode: 'deliver_all', dry_run: false, stop_requested: false }, null).cls, 'rsi-pill--green');
  assert.equal(formatRunBadge({ mode: 'rsi_evolve', dry_run: false, stop_requested: true }, null).cls, 'rsi-pill--yellow');
  assert.equal(formatRunBadge(null, { current_stage: 'failed', last_error: 'no_target' }).cls, 'rsi-pill--red');
  assert.equal(formatRunBadge(null, null).cls, 'rsi-pill--muted');
});
