"""Cold DWA publication checks use the same measured interval as route renewal."""
from dataclasses import replace

import pytest

from plugins.navi.odom import PlanarPose
from test_navi_dwa_publish import acquired_scene, observation_card


def cold_card(monkeypatch):
    card, packets, clock, snapshot = observation_card(monkeypatch, body=False, live_target=True)
    assert not packets and not card._wire_moving and card._wire_dwa_origin is None
    card._descriptor["rate"]["watchdog_ms"] = card._config.watchdog_ms = 500
    _, depth, odom, _ = snapshot[0]
    pose = PlanarPose(1000, ("odom",), 0., 0., 0.)
    odom.update(motion_pose=pose, obstacle_pose=pose)
    depth["obstacle_capture_pose"] = pose
    original_map = depth["map"].copy()

    def feed(stamp, rate=(.1, 0., 0.), *, fresh=False, position=None):
        objects, depth, previous, receipt = snapshot[0]
        current = replace(pose, stamp_ms=stamp, x=(stamp - 1000) / 10000 if position is None else position)
        if fresh:
            depth = dict(depth, map=original_map - current.x, frame_id=stamp, capture_ms=stamp,
                         control_ms=stamp, source_stamp_ns=stamp, obstacle_capture_pose=current)
        odom = dict(previous, vx=rate[0], vy=rate[1], wz=rate[2], motion_pose=current,
                    obstacle_pose=current, source_sample_id=stamp, received_ms=stamp,
                    velocity_history=(*previous["velocity_history"], (stamp, stamp, rate)))
        snapshot[0] = (acquired_scene(dict(objects, timestamp=stamp / 1000), depth, odom, stamp)
                       if fresh else (objects, depth, odom, receipt))
        clock[0] = stamp

    return card, packets, clock, snapshot, feed


@pytest.mark.parametrize("noisy", [False, True], ids=["steady", "lateral-readout-noise"])
def test_cold_first_send_survives_feedback_updates_and_later_fresh_plans(monkeypatch, noisy):
    card, packets, clock, snapshot, feed = cold_card(monkeypatch)
    recheck = card._recheck_dwa_motion

    def feedback_during_check(*args, **kwargs):
        result = recheck(*args, **kwargs)
        # Independent absolute pose follows .1 m/s straight physical motion.
        # Only lateral readout crosses zero while the complete sweep is checked.
        feed(clock[0] + 10, (.1, -snapshot[0][2]["vy"], 0.))
        return result

    monkeypatch.setattr(card, "_recheck_dwa_motion", feedback_during_check)
    for stamp in range(1100, 2101, 100):
        feed(stamp, (.1, .001 if noisy else 0., 0.), fresh=True)
        message = card.next_command()
        assert card._last_decision.dwa_acceptance is not None and message["values"][0] > 0.
        card._stage_command(message, card._output_epoch)
        card._dispatch_command()
        assert packets, "The first unsent route must not depend on an incumbent to retry"
        assert clock[0] - packets[-1]["stamp_ms"] < card._config.watchdog_ms
        assert all(any(packet["values"]) for packet in packets)
        assert card._wire_forward_check.motion_guard.trace.stopped
        if stamp == 1100 and noisy:
            bounds = card._wire_forward_check.motion_guard.trace.initial_body_bounds
            assert bounds is not None and bounds[0][1] <= -.001 < .001 <= bounds[1][1]

    assert packets[0]["stamp_ms"] < 1200 and packets[-1]["stamp_ms"] >= 2000
    assert all(packet["stamp_ms"] + packet["ttl_ms"]
               <= packet["obs_stamp_ms"] + card._config.max_obs_age_ms for packet in packets)


def test_cold_first_send_learns_when_the_full_check_takes_longer_than_the_cached_check(monkeypatch):
    card, packets, clock, snapshot, feed = cold_card(monkeypatch)
    feed(1100, fresh=True)
    message = card.next_command()
    original_end = message["stamp_ms"] + message["ttl_ms"]
    recheck = card._recheck_dwa_motion
    checks = []

    def acceleration_during_check(*args, **kwargs):
        result = recheck(*args, **kwargs)
        checks.append(result)
        duration = 10 if len(checks) == 1 else 60
        previous = snapshot[0][2]
        speed = previous["vx"] + card._config.motion_acceleration[0] * duration / 1000
        position = previous["motion_pose"].x + duration / 1000 * (previous["vx"] + speed) / 2
        feed(clock[0] + duration, (speed, 0., 0.), position=position)
        return result

    monkeypatch.setattr(card, "_recheck_dwa_motion", acceleration_during_check)
    card._stage_command(message, card._output_epoch)
    card._dispatch_command()
    assert packets and any(packets[-1]["values"]), "A measured longer retry must not restart at a 10 ms window"
    assert clock[0] < original_end
    assert all(packet["stamp_ms"] + packet["ttl_ms"] <= original_end for packet in packets)
    proof = card._wire_forward_check
    assert proof.motion_guard.trace.stopped
    bounds = proof.motion_guard.trace.initial_body_bounds
    assert bounds is not None and bounds[0][0] <= snapshot[0][2]["vx"] <= bounds[1][0]


@pytest.mark.parametrize("rate_hz", [2., 5., 10.])
def test_cold_interval_first_send_is_not_tied_to_a_particular_publish_rate(monkeypatch, rate_hz):
    card, packets, clock, snapshot, feed = cold_card(monkeypatch)
    card._rate_hz = rate_hz
    feed(1100, (.1, .001, 0.), fresh=True)
    message = card.next_command()
    end = message["stamp_ms"] + message["ttl_ms"]
    recheck = card._recheck_dwa_motion

    def noisy_check(*args, **kwargs):
        result = recheck(*args, **kwargs)
        feed(clock[0] + 10, (.1, -snapshot[0][2]["vy"], 0.))
        return result

    monkeypatch.setattr(card, "_recheck_dwa_motion", noisy_check)
    card._stage_command(message, card._output_epoch)
    card._dispatch_command()
    assert packets and all(any(packet["values"]) for packet in packets)
    assert all(packet["stamp_ms"] + packet["ttl_ms"] <= end for packet in packets)


def test_longer_uncached_check_is_remembered_after_the_unsent_work_is_discarded(monkeypatch):
    card, packets, clock, snapshot, feed = cold_card(monkeypatch)
    recheck = card._recheck_dwa_motion
    checks = []

    def advance(stamp, *, fresh=False, accelerate=False):
        previous = snapshot[0][2]
        dt = (stamp - clock[0]) / 1000
        speed = previous["vx"] + (card._config.motion_acceleration[0] * dt if accelerate else 0.)
        position = previous["motion_pose"].x + dt * (previous["vx"] + speed) / 2
        feed(stamp, (speed, 0., 0.), fresh=fresh, position=position)

    def feedback_during_check(*args, **kwargs):
        result = recheck(*args, **kwargs)
        checks.append(result is not None and result[3] is args[0])
        advance(clock[0] + (10 if len(checks) == 1 else 60), accelerate=True)
        return result

    monkeypatch.setattr(card, "_recheck_dwa_motion", feedback_during_check)
    for stamp in (1100, 1300):
        checks.clear()
        advance(stamp, fresh=True)
        message = card.next_command()
        end = message["stamp_ms"] + message["ttl_ms"]
        # A legitimate sample between planning and the publisher makes the
        # first check a full sweep rather than the cached-comparison path.
        advance(stamp + 5, accelerate=True)
        card._stage_command(message, card._output_epoch)
        card._dispatch_command()
        assert checks and not checks[0]
        assert len(checks) - sum(checks) <= 2, "Each visit has a finite full-sweep budget"
        if stamp == 1100:
            assert not packets and card._scheduled_command is None
        else:
            assert packets and any(packets[-1]["values"]), "The new plan must retain the observed 60 ms check duration"
            assert packets[-1]["stamp_ms"] + packets[-1]["ttl_ms"] <= end
            proof = card._wire_forward_check
            assert proof.motion_guard.trace.stopped
            bounds = proof.motion_guard.trace.initial_body_bounds
            assert bounds is not None and bounds[0][0] <= snapshot[0][2]["vx"] <= bounds[1][0]


def test_recent_long_window_is_used_by_the_first_uncached_sweep(monkeypatch):
    card, packets, clock, snapshot, feed = cold_card(monkeypatch)
    recheck = card._recheck_dwa_motion
    checks = []

    def feedback_during_check(*args, **kwargs):
        result = recheck(*args, **kwargs)
        checks.append(result)
        feed(clock[0] + 150, (.1, -snapshot[0][2]["vy"], 0.))
        return result

    monkeypatch.setattr(card, "_recheck_dwa_motion", feedback_during_check)
    for stamp in (1100, 1410):
        checks.clear()
        feed(stamp, (.1, .001, 0.), fresh=True)
        message = card.next_command()
        end = message["stamp_ms"] + message["ttl_ms"]
        if stamp == 1410:
            assert card._recent_feedback_window(stamp) == 150
        # Force a complete sweep; the original planning proof cannot cover
        # this later independent sample by an unchanged-input comparison.
        feed(stamp + 5, (.1, -.001, 0.))
        card._stage_command(message, card._output_epoch)
        card._dispatch_command()
        assert all(result is not None and result[2] for result in checks)
        if stamp == 1100:
            # Learning 150 ms by two complete checks cannot fit this packet's
            # original 250 ms lifetime. It must expire without being sent.
            assert len(checks) == 2 and not packets
        else:
            # The next fresh plan must use its recent duration immediately;
            # another nominal check plus retry would always expire again.
            assert len(checks) == 1
            assert checks[0][3].motion_guard.trace.initial_body_bounds is not None
            assert packets and any(packets[-1]["values"])
            assert packets[-1]["stamp_ms"] + packets[-1]["ttl_ms"] <= end


@pytest.mark.parametrize("change", ["cancel", "expiry", "obstacle", "missing_axis", "frame", "overspeed"])
def test_cold_first_send_interval_does_not_bypass_physical_or_owner_vetoes(monkeypatch, change):
    card, packets, clock, snapshot, feed = cold_card(monkeypatch)
    feed(1100, (.1, .001, 0.), fresh=True)
    message = card.next_command()
    original_end = message["stamp_ms"] + message["ttl_ms"]
    recheck = card._recheck_dwa_motion
    checks = []

    def feedback_then_veto(*args, **kwargs):
        result = recheck(*args, **kwargs)
        checks.append(result)
        feed(clock[0] + 10, (.1, -snapshot[0][2]["vy"], 0.))
        if len(checks) == 2:
            if change == "cancel":
                card._cancel_scheduled_motion(stop=(clock[0], "operator", False))
            elif change == "expiry":
                clock[0] = original_end
            elif change == "obstacle":
                objects, depth, odom, receipt = snapshot[0]
                image = depth["map"].copy()
                image[220:370, 302:338] = .10
                snapshot[0] = objects, dict(depth, map=image, frame_id=clock[0], capture_ms=clock[0],
                                           control_ms=clock[0], source_stamp_ns=clock[0],
                                           obstacle_capture_pose=odom["motion_pose"]), odom, receipt
            elif change == "missing_axis":
                odom = snapshot[0][2]
                odom["vy"] = None
                odom["velocity_history"] = (*odom["velocity_history"][:-1], (clock[0], clock[0], None))
            elif change == "frame":
                odom = snapshot[0][2]
                odom["motion_pose"] = odom["obstacle_pose"] = replace(odom["motion_pose"], frame=("reset",))
            else:
                odom = snapshot[0][2]
                odom.update(vx=1., velocity_history=(*odom["velocity_history"][:-1], (clock[0], clock[0], (1., odom["vy"], 0.))))
        return result

    monkeypatch.setattr(card, "_recheck_dwa_motion", feedback_then_veto)
    card._stage_command(message, card._output_epoch)
    card._dispatch_command()
    assert len(checks) >= 2 and all(result is not None and result[2] for result in checks[:2])
    assert not any(any(packet["values"]) for packet in packets)
    assert not card._wire_moving
