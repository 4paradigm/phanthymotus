"""Public rotation actions share one selected target and one completion decision."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from plugins.navi import plugin as navi_plugin
from plugins.navi import policy as P
from test_navi_card import _FakeNode, _card
from test_navi_rotate_to import _head_servo_descriptor, _loco_servo_descriptor


def _start(monkeypatch, actuator="auto", **options):
    clock = [1000.0]
    monkeypatch.setattr(navi_plugin.time, "time", lambda: clock[0])
    node = _FakeNode()
    card = _card(**options)
    card._open_publisher = lambda: setattr(card, "_node", node)
    assert card.dispatch("navi", {
        "action": "start",
        "input_topics": ["/cam/objects", "/cam/visual_depth_summary"],
        "control_interfaces": {"0": _loco_servo_descriptor(), "2": _head_servo_descriptor()},
    })["state"] == "running"
    action = card.dispatch("navi", {"action": "rotate_to", "actuator": actuator,
                                    "target": "chair", "continuous": False})
    inputs = {topic: cb for _, topic, cb, _ in node.subscription_details}
    calls = []
    card._post_acp = lambda *args: calls.append(args)

    def observation(positions):
        clock[0] += .1
        payload = {"timestamp": clock[0], "objects": [
            {"name": "chair", "position": [x, y], "confidence": confidence}
            for x, y, confidence in positions
        ]}
        inputs["/cam/objects"](SimpleNamespace(data=json.dumps(payload)))

    return card, observation, action["action_id"], calls


def test_auto_yaw_and_pitch_use_same_measured_target(monkeypatch):
    card, obs, _, _ = _start(monkeypatch)
    # Left/up is farther and more confident. Right/down is the selected near chair.
    for _ in range(3):
        obs([(-.7, -.6, .98), (.7, .6, .76)])
        card._depth_bands = {"left": 5.0, "right": 1.0}
        card._depth_ms = card._objects_ms
        base = card.next_command()
    assert base["values"][4] == 0.0 and base["values"][5] < 0
    assert card._last_head_message["values"][4] > 0
    assert card._last_decision.distance_m == 1.0


def test_auto_completion_requires_fresh_frames_and_both_axes(monkeypatch):
    card, obs, _, _ = _start(monkeypatch)
    obs([(0, .6, .9)])
    for _ in range(3):
        card.next_command()
    assert card._state.rotate_hits == 1
    for _ in range(2):
        obs([(0, .6, .9)])
        card.next_command()
    assert card._last_decision.status == P.ALIGNING
    assert card._last_head_message["values"][4] > 0.0
    obs([(0, .02, .9)])
    card.next_command()
    assert card._last_decision.status == P.ARRIVED
    assert card._last_head_message["values"] == [0.0] * 6


@pytest.mark.parametrize("actuator", ["auto", "head"])
def test_head_pitch_progress_survives_idle_window_then_fails_if_stalled(monkeypatch, actuator):
    card, obs, _, _ = _start(monkeypatch, actuator, idle_timeout_s=.6)
    for i in range(20):
        obs([(0, .95 - .02 * i, .9)])
        card.next_command()
    assert card._last_decision.status == P.ALIGNING
    assert card._last_head_message["values"][4] > 0
    for _ in range(8):
        obs([(0, .57, .9)])
        card.next_command()
    assert card._last_decision.status == P.FAILED
    assert "没有改善" in card._last_decision.reason
    assert card._last_head_message["values"] == [0.0] * 6


def test_head_stop_delivery_precedes_one_shot_success(monkeypatch):
    card, obs, action_id, _ = _start(monkeypatch, "head")
    card._publisher = SimpleNamespace(publish=lambda msg: None)
    card._head_publisher = SimpleNamespace(publish=lambda msg: None)
    for _ in range(3):
        obs([(.4, .4, .9)])
        card._tick()

    def reject_stop(_):
        raise RuntimeError("stop publish failed")

    card._head_publisher = SimpleNamespace(publish=reject_stop)
    obs([(0, 0, .9)])
    card._tick()
    assert card._acp_action_id == action_id
    assert not card._state.arrived
    assert card._last_decision.status == "publish_failed"

    sent = []
    card._head_publisher = SimpleNamespace(publish=lambda m: sent.append(json.loads(m.data)))
    card._tick()
    assert sent[-1]["values"] == [0.] * 6
    assert card._last_decision.status == P.ARRIVED
    assert not card._acp_action_id


def test_stationary_odometry_cannot_complete_a_chassis_search():
    cfg = P.Config(search_sweep_rad=.2, search_timeout_s=1.)
    state = P.State(target="chair", mode="rotate", rotate_search=True, rotate_continuous=False)
    for i in range(12):
        decision = P.step(detections={"timestamp": i, "objects": []}, depth=None,
                          odom={"wz": 0.0}, config=cfg, state=state, dt=.1)
    assert state.searched_rad == 0.
    assert decision.status == P.FAILED and "未完成一圈" in decision.reason
