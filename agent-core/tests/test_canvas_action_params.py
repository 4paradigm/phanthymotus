"""
test_canvas_action_params.py — sensor cards must honor `x-action-params` just
like processor/actuator cards, and hidden fields must not be submitted on exec.

Run: cd agent-core && PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest tests/test_canvas_action_params.py -q
"""

from __future__ import annotations

import json
import pathlib
import shutil
import subprocess

import pytest

WEB = pathlib.Path(__file__).resolve().parents[1] / "web"
CANVAS_JS = WEB / "js" / "canvas.js"


def _extract_bind_action_params(source: str) -> str:
    marker = "function _bindActionParams(el, schema)"
    start = source.index(marker)
    brace = source.index("{", start)
    depth = 0
    i = brace
    while i < len(source):
        if source[i] == "{":
            depth += 1
        elif source[i] == "}":
            depth -= 1
            if depth == 0:
                return source[start : i + 1]
        i += 1
    raise AssertionError("Unclosed _bindActionParams")


def test_canvas_js_valid_syntax():
    node = shutil.which("node")
    if not node:
        pytest.skip("node not installed")
    res = subprocess.run([node, "--check", str(CANVAS_JS)], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr


def test_sensor_and_default_branches_both_bind_action_params():
    source = CANVAS_JS.read_text(encoding="utf-8")
    sensor_idx = source.index("} else if (effectiveType === 'sensor') {")
    else_idx = source.index("} else {\n    // Actuator/processor/default card")
    end_idx = source.index("function _fmtColorClass(", else_idx)

    sensor_branch = source[sensor_idx:else_idx]
    default_branch = source[else_idx:end_idx]

    assert "_bindActionParams(el, schema)" in sensor_branch
    assert "_bindActionParams(el, schema)" in default_branch
    assert "_applyActionParams" not in default_branch  # no duplicated inline copy


def test_execute_card_skips_hidden_action_param_fields():
    source = CANVAS_JS.read_text(encoding="utf-8")
    exec_start = source.index("async function _executeCard(")
    exec_end = source.index("// Inject instance_id", exec_start)
    exec_body = source[exec_start:exec_end]
    assert "field.style.display === 'none'" in exec_body


def test_bind_action_params_runtime_behavior_in_node():
    node = shutil.which("node")
    if not node:
        pytest.skip("node not installed")

    fn_source = _extract_bind_action_params(CANVAS_JS.read_text(encoding="utf-8"))
    harness = fn_source + """
let redrawCount = 0;
let allowEdit = true;
function _scheduleRedraw() { redrawCount += 1; }
async function _ensureEdit() { return allowEdit; }

function makeField(key, tagName, value) {
  const input = { dataset: { key }, value, tagName, _listeners: {}, addEventListener(ev, fn) { this._listeners[ev] = fn; } };
  const field = {
    style: { display: '' },
    querySelector(sel) {
      if (sel === '.canvas-field-input') return input;
      return null;
    },
  };
  return { field, input };
}

const action = makeField('action', 'SELECT', 'read');
const room = makeField('room', 'INPUT', 'https://live.bilibili.com/6925114');
const includeEnter = makeField('include_enter', 'SELECT', 'false');
const bufferSize = makeField('buffer_size', 'INPUT', '200');
const fields = [action.field, room.field, includeEnter.field, bufferSize.field];

const el = {
  querySelector(sel) {
    if (sel === '.canvas-field-input[data-key="action"]') return action.input;
    return null;
  },
  querySelectorAll(sel) {
    if (sel === '.canvas-field') return fields;
    return [];
  },
};

const schema = {
  'x-action-params': {
    read: { params: ['room', 'include_enter', 'buffer_size'] },
    disconnect: { params: [] },
  },
};

(async () => {
  _bindActionParams(el, schema);
  const initialDisplays = fields.map(f => f.style.display);

  // Switch to zero-param disconnect action -> hides room/include_enter/buffer_size
  action.input.value = 'disconnect';
  await action.input._listeners.change();
  const disconnectDisplays = fields.map(f => f.style.display);

  // Deny edit -> reverts action value and visibility to disconnect
  allowEdit = false;
  action.input.value = 'read';
  await action.input._listeners.change();
  const deniedAction = action.input.value;
  const deniedDisplays = fields.map(f => f.style.display);

  // Allow edit again -> switch back to read shows fields
  allowEdit = true;
  action.input.value = 'read';
  await action.input._listeners.change();
  const restoredDisplays = fields.map(f => f.style.display);

  console.log(JSON.stringify({
    initialDisplays,
    disconnectDisplays,
    deniedAction,
    deniedDisplays,
    restoredDisplays,
    redrawCount,
  }));
})();
"""
    res = subprocess.run([node, "-e", harness], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
    data = json.loads(res.stdout.strip())
    assert data["initialDisplays"] == ["", "", "", ""]
    assert data["disconnectDisplays"] == ["", "none", "none", "none"]
    assert data["deniedAction"] == "disconnect"
    assert data["deniedDisplays"] == ["", "none", "none", "none"]
    assert data["restoredDisplays"] == ["", "", "", ""]
    assert data["redrawCount"] == 4
