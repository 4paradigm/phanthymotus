"""A selected plan is published once per control tick without geometric rechecks."""
from dataclasses import replace

import pytest

from plugins.navi import plugin
from test_navi_dwa_publish import advance_snapshot, direct_tracking_card, selected_card
from test_navi_dwa_integration import advance_case, card_for_case


def no_geometry(*args, **kwargs):
    raise AssertionError("publication recalculated planned geometry")


def test_first_send_and_timer_use_selected_plan_without_geometry(monkeypatch):
    card, packets, clock, _, message = selected_card(monkeypatch, body=False, live_target=True)
    for name in ("_fresh_first_send", "_recheck_forward", "_recheck_dwa_motion",
                 "_outgoing_person_standoff", "_wire_state_evidence", "_wire_sweep_reason",
                 "_reconcile_motion_proof", "_check_route_control"):
        monkeypatch.setattr(card, name, no_geometry, raising=False)
    assert card._stage_command(message, card._output_epoch)
    assert packets[-1]["values"] == message["values"]
    first_end = message["stamp_ms"] + message["ttl_ms"]
    clock[0] += min(50, message["ttl_ms"] // 2)
    card._dispatch_command()
    assert len(packets) == 2
    assert packets[-1]["values"] == message["values"]
    assert packets[-1]["obs_stamp_ms"] == message["obs_stamp_ms"]
    assert packets[-1]["stamp_ms"] + packets[-1]["ttl_ms"] <= first_end
    assert packets[-1]["seq"] > packets[0]["seq"]
    assert all("state_evidence" not in packet for packet in packets)


@pytest.mark.parametrize("distance", [.10, .25])
def test_changed_obstacle_is_consumed_by_planner_not_publisher(monkeypatch, distance):
    card, packets, clock, snapshot, message = selected_card(monkeypatch, body=False, live_target=True)
    advance_snapshot(snapshot, clock, 1010, obstacle=True)
    snapshot[0][1]["map"][220:370, 302:338] = distance
    assert card._stage_command(message, card._output_epoch)
    assert packets[-1]["values"] == message["values"]
    next_message = card.next_command()
    assert next_message is not None
    assert next_message["values"][0] < message["values"][0]
    if distance == .10:
        assert not any(next_message["values"]), "the next plan must handle the blocked stopping corridor"
    card._stage_command(next_message, card._output_epoch)
    assert packets[-1]["values"] == next_message["values"]


def test_new_receipt_cannot_extend_a_plan_that_was_not_replanned(monkeypatch):
    card, packets, clock, snapshot, message = selected_card(monkeypatch, body=False, live_target=True)
    assert card._stage_command(message, card._output_epoch)
    deadline = message["stamp_ms"] + message["ttl_ms"]
    advance_snapshot(snapshot, clock, deadline + 1)
    before = sum(any(packet["values"]) for packet in packets)
    card._dispatch_command()
    assert sum(any(packet["values"]) for packet in packets) == before


@pytest.mark.parametrize("event", ["pause", "expiry"])
def test_final_serialization_keeps_transport_window_and_pause(monkeypatch, event):
    card, packets, clock, _, message = selected_card(monkeypatch, body=True, live_target=True)
    dumps = plugin.json.dumps
    intercepted = []

    def serialize(value, *args, **kwargs):
        encoded = dumps(value, *args, **kwargs)
        if isinstance(value, dict) and value.get("schema") == "motus.control/1" and any(value["values"]):
            intercepted.append(True)
            if event == "pause":
                card._paused = True
            else:
                clock[0] = message["stamp_ms"] + message["ttl_ms"] + 1
        return encoded

    monkeypatch.setattr(plugin.json, "dumps", serialize)
    card._publish_command(message)
    assert intercepted
    assert not any(any(packet["values"]) for packet in packets)


@pytest.mark.parametrize("body", [False, True])
@pytest.mark.parametrize("wall_elapsed,mono_elapsed", [(220, 220), (30, 220)])
def test_slow_direct_plan_cannot_start_a_new_admission_window(monkeypatch, body, wall_elapsed, mono_elapsed):
    card, packets, clock = direct_tracking_card(monkeypatch, body=body)
    card._ttl_ms = 100
    monotonic_ms = [clock[0]]
    monkeypatch.setattr(plugin.time, "monotonic", lambda: monotonic_ms[0] / 1000)
    step = plugin.policy_mod.step

    def slow_plan(**kwargs):
        decision = step(**kwargs)
        clock[0] += wall_elapsed
        monotonic_ms[0] += mono_elapsed
        return decision

    monkeypatch.setattr(plugin.policy_mod, "step", slow_plan)
    message = card.next_command()
    assert message is None or not any(message["values"])
    if message is not None:
        card._stage_command(message, card._output_epoch)
    assert not any(any(packet["values"]) for packet in packets)


@pytest.mark.parametrize("wall_rollback_ms", [0, 60])
def test_new_bearings_do_not_renew_the_metric_point_consumed_by_direct_plan(monkeypatch, wall_rollback_ms):
    card, _, clock = direct_tracking_card(monkeypatch, body=False)
    card._descriptor["rate"]["max_obs_age_ms"] = 800
    card._config.max_depth_age_ms = 800
    card._config.max_obs_age_ms = 500
    snapshot = [card._observation_snapshot(with_capture_timing=True)]
    monkeypatch.setattr(card, "_observation_snapshot", lambda **_: snapshot[0])
    first = card.next_command()
    assert first is not None and any(first["values"])
    fix = card._state.tracker.track.measured_point
    fix = replace(fix, metric_receipt_tick_ms=1000, visibility_receipt_tick_ms=1000)
    card._state.tracker.track.measured_point = fix
    assert fix.metric_receipt_ms == 1000
    for stamp in (1100, 1200, 1300, 1400, 1490):
        advance_snapshot(snapshot, clock, stamp)
        snapshot[0][1].pop("target_observation", None)
        if stamp == 1490:
            monkeypatch.setattr(plugin.time, "monotonic", lambda: (clock[0] + wall_rollback_ms) / 1000)
        message = card.next_command()
    if wall_rollback_ms:
        assert message is None or not any(message["values"])
        return
    assert message is not None and any(message["values"])
    assert message["obs_stamp_ms"] == fix.metric_receipt_ms
    assert message["stamp_ms"] + message["ttl_ms"] <= fix.state_deadline_ms


@pytest.mark.parametrize("scheduled", [False, True])
def test_wire_sequence_and_command_history_count_only_actual_writes(monkeypatch, scheduled):
    card, packets, clock = direct_tracking_card(monkeypatch, body=False)
    card._wire_seq = 40
    message = card.next_command()
    if scheduled:
        card._stage_command(message, card._output_epoch)
    else:
        card._publish_command(message)
    assert packets[-1]["seq"] == 41
    first = packets[-1]
    clock[0] += 50
    if scheduled:
        card._dispatch_command()
    else:
        card._publish_command(message)
    assert packets[-1]["seq"] == 42
    assert packets[-1]["obs_stamp_ms"] == first["obs_stamp_ms"]
    assert packets[-1]["stamp_ms"] + packets[-1]["ttl_ms"] <= first["stamp_ms"] + first["ttl_ms"]
    history = card._published_commands.snapshot()
    assert history.bounds(first["stamp_ms"], clock[0], max_linear=1., max_angular=1.).unknown_ms == 0


def test_preview_does_not_count_as_executed_motion(monkeypatch):
    card, packets, _ = direct_tracking_card(monkeypatch, body=False)
    original = card._command_window
    message = card.next_command()
    assert message is not None and any(message["values"])
    assert card._command_window == original
    assert not packets


def test_timed_dwa_plan_stops_at_original_end_without_a_buffered_scan(monkeypatch):
    card, packets, clock, _, message = selected_card(monkeypatch, body=True, live_target=True)
    seq, origin = card._staged_dwa_command
    origin = replace(origin, acceptance=replace(origin.acceptance, angle_controlled=True))
    card._staged_dwa_command = seq, origin
    assert not card._state.active_scan.buffered_turn
    card._stage_command(message, card._output_epoch)
    work = card._scheduled_command
    assert work.sent and work.turn is None and work.leg is None
    clock[0] = work.expires_ms
    card._dispatch_command()
    assert not any(packets[-1]["values"])
    assert card._output_stop is not None


def test_failed_takeover_preserves_the_live_incumbent_owner(monkeypatch):
    config, state, depth, odom = advance_case(body=False)
    scan = state.active_scan
    scan.phase, scan.route_segment, scan.advance_m = "turn", False, None
    scan.origin, scan.origin_set = scan.pose, True
    scan.observed_vantages.append((0., 0., -.8))
    card, packets = card_for_case(monkeypatch, config, state, depth, odom)
    card._command_timer = object()
    clock = [1000]
    monkeypatch.setattr(plugin.time, "time", lambda: clock[0] / 1000)
    monkeypatch.setattr(plugin.time, "monotonic", lambda: clock[0] / 1000)

    def feed(stamp, yaw):
        clock[0] = stamp
        view = dict(depth, frame_id=stamp, control_ms=stamp, source_stamp_ns=stamp)
        feedback = dict(odom, received_ms=stamp, source_sample_id=stamp, wz=yaw,
                        velocity_history=((stamp, stamp, (0., 0., yaw)),))
        monkeypatch.setattr(card, "_observation_snapshot", lambda **_: (None, view, feedback, stamp))

    feed(1000, 0.)
    card._tick()
    previous = card._scheduled_command
    assert previous.sent and packets[-1]["values"][5] < 0
    feed(1100, -.12)
    takeover = card.next_command()
    assert takeover["values"][0] > 0 and card._staged_dwa_command[1].handoff
    publish = card._publisher.publish

    def fail_once(_):
        raise RuntimeError("transient first takeover write")

    monkeypatch.setattr(card._publisher, "publish", fail_once)
    card._stage_command(takeover, card._output_epoch)
    assert card._scheduled_command is previous
    monkeypatch.setattr(card._publisher, "publish", publish)
    clock[0] = 1110
    card._dispatch_command()
    assert len(packets) == 2
    assert packets[-1]["values"] == packets[0]["values"]
    assert packets[-1]["obs_stamp_ms"] == packets[0]["obs_stamp_ms"]
    assert packets[-1]["stamp_ms"] + packets[-1]["ttl_ms"] <= previous.expires_ms
