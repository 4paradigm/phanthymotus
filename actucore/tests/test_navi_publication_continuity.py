"""Unsent plans do not become the controller's motion history."""
import pytest

from plugins.navi import plugin
from test_navi_dwa_publish import advance_snapshot, direct_tracking_card, selected_card


def test_first_preview_does_not_invent_an_executed_request(monkeypatch):
    card, packets, _ = direct_tracking_card(monkeypatch, body=False)
    initial = card._state.commanded
    proposal = card.next_command()
    assert proposal is not None and any(proposal["values"])
    assert not packets
    assert card._state.commanded == initial
    assert card._state.commanded_vx == initial[0]


def test_unsent_obstacle_stop_preserves_the_actual_wire_twist(monkeypatch):
    card, packets, clock, snapshot, first = selected_card(monkeypatch, body=False, live_target=True)
    assert card._stage_command(first, card._output_epoch)
    actual = card._wire_twist
    advance_snapshot(snapshot, clock, 1010, obstacle=True)
    snapshot[0][1]["map"][220:370, 302:338] = .10

    stop = card.next_command()

    assert stop is not None and not any(stop["values"])
    assert card._state.commanded == actual
    assert card._state.commanded_vx == actual[0]
    assert len(packets) == 1
    assert card._stage_command(stop, card._output_epoch)
    assert card._state.commanded == (0., 0., 0.)


def test_veto_of_a_new_plan_does_not_erase_the_live_request(monkeypatch):
    card, packets, clock, snapshot, first = selected_card(monkeypatch, body=False, live_target=True)
    assert card._stage_command(first, card._output_epoch)
    incumbent = card._scheduled_command
    actual = card._wire_twist
    advance_snapshot(snapshot, clock, 1010)
    candidate = card.next_command()
    assert candidate is not None and any(candidate["values"])
    origin = card._staged_dwa_command[1]

    card._veto_dwa(origin, "publish_expired")

    assert card._scheduled_command is incumbent
    assert card._state.commanded == actual
    assert card._state.commanded_vx == actual[0]
    clock[0] = 1020
    card._dispatch_command()
    assert len(packets) == 2 and packets[-1]["values"] == first["values"]
    assert packets[-1]["stamp_ms"] + packets[-1]["ttl_ms"] <= incumbent.expires_ms


def test_failed_write_never_becomes_acceleration_history(monkeypatch):
    card, packets, clock, _, first = selected_card(monkeypatch, body=False, live_target=True)
    assert card._stage_command(first, card._output_epoch)
    first_twist = card._wire_twist
    clock[0] = 1050
    stop = card._command_message([0.] * 6, clock[0] / 1000, clock[0])
    transport = card._publisher.publish

    def fail(_):
        raise RuntimeError("transport unavailable")

    monkeypatch.setattr(card._publisher, "publish", fail)
    with pytest.raises(RuntimeError, match="transport unavailable"):
        card._publish_command(stop)
    assert card._wire_twist == first_twist
    assert card._published_acceleration(clock[0]) is None
    assert len(card._published_commands.snapshot().rows) == 1

    monkeypatch.setattr(card._publisher, "publish", transport)
    clock[0] = 1100
    card._publish_command(card._command_message([0.] * 6, 1.1, 1100))
    assert card._published_acceleration(1100) == pytest.approx(tuple(-v / .1 for v in first_twist))
    assert card._state.commanded == (0., 0., 0.)


def test_repeated_writes_have_zero_acceleration_and_expired_history_is_absent(monkeypatch):
    card, _, clock, _, first = selected_card(monkeypatch, body=False, live_target=True)
    assert card._stage_command(first, card._output_epoch)
    clock[0] = 1050
    card._dispatch_command()
    assert card._published_acceleration(1050) == (0., 0., 0.)
    clock[0] += card._config.watchdog_ms + 1
    assert card._published_acceleration(clock[0]) is None


def test_pausing_with_failed_stop_retains_actual_motion_until_write_succeeds(monkeypatch):
    card, _, clock, _, first = selected_card(monkeypatch, body=False, live_target=True)
    assert card._stage_command(first, card._output_epoch)
    actual = card._wire_twist
    transport = card._publisher.publish

    def fail(_):
        raise RuntimeError("temporary stop delivery failure")

    monkeypatch.setattr(card._publisher, "publish", fail)
    card._halt(True)
    assert card._paused
    assert card._state.commanded == actual
    assert card._state.commanded_vx == actual[0]
    monkeypatch.setattr(card._publisher, "publish", transport)
    clock[0] += 50
    card._dispatch_command()
    assert card._state.commanded == (0., 0., 0.)


def test_interrupted_plan_keeps_the_incumbent_only_until_its_original_window(monkeypatch):
    card, packets, clock, _, first = selected_card(monkeypatch, body=False, live_target=True)
    assert card._stage_command(first, card._output_epoch)
    incumbent = card._scheduled_command

    def interrupted(**_):
        raise RuntimeError("local route search interrupted")

    monkeypatch.setattr(plugin.policy_mod, "step", interrupted)
    clock[0] = 1010
    card._tick()
    assert card._scheduled_command is incumbent
    assert "local route search interrupted" in card._last_error
    clock[0] = 1020
    card._dispatch_command()
    assert len(packets) == 2
    assert packets[-1]["values"] == first["values"]
    assert packets[-1]["stamp_ms"] + packets[-1]["ttl_ms"] <= incumbent.expires_ms
    clock[0] = incumbent.expires_ms + 1
    card._dispatch_command()
    assert len(packets) == 2


def test_unsent_legacy_stop_keeps_the_actual_command_window(monkeypatch):
    card, packets, clock, _, first = selected_card(monkeypatch, body=False, live_target=True)
    assert card._stage_command(first, card._output_epoch)
    window = card._command_window
    card._config.local_controller = "legacy"
    clock[0] = 1010
    monkeypatch.setattr(plugin.policy_mod, "step", lambda **_: plugin.policy_mod.Decision(
        None, plugin.policy_mod.AVOIDING, "inconclusive planning tick"))

    stop = card.next_command()

    assert stop is not None and not any(stop["values"])
    assert len(packets) == 1
    assert card._command_window == window
    assert card._stage_command(stop, card._output_epoch)
    assert card._command_window == (0., 0.)


@pytest.mark.parametrize("controller", ["legacy", "dwa"])
def test_actual_command_response_is_available_without_a_depth_frame(monkeypatch, controller):
    card, _, clock, _, first = selected_card(monkeypatch, body=False, live_target=True)
    assert card._stage_command(first, card._output_epoch)
    card._config.local_planning = False
    card._config.local_controller = controller
    card._config.stuck_window_s = .3
    card._config.motion_acceleration = (.08, .2, .8)
    card._depth_ms = 0
    state = plugin.policy_mod.State()
    seen = []
    monkeypatch.setattr(card, "_observation_snapshot", lambda **kwargs:
                        plugin.NaviPlugin._observation_snapshot(card, **kwargs))

    def inspect_response(**inputs):
        assert inputs["depth"] is None
        odom = inputs["odom"]
        assert odom["control_ms"] == clock[0]
        history = odom["published_commands"]
        assert history.rows == card._published_commands.snapshot().rows
        assert not plugin.policy_mod._stuck(odom, state, card._wire_twist[0], .1,
                                            card._config, history=history, now=odom["control_ms"])
        seen.append(odom["control_ms"])
        return plugin.policy_mod.Decision(None, plugin.policy_mod.BLIND)

    monkeypatch.setattr(plugin.policy_mod, "step", inspect_response)
    for now in range(1100, 1401, 100):
        clock[0] = now
        card._odom = dict(vx=.08 * (now - 1000) / 1000, vy=0., wz=0.)
        card._odom_ms = card._odom_received_ms = card._odom_received_tick_ms = now
        card.next_command()
    assert seen == [1100, 1200, 1300, 1400]
