"""Committed-route repairs keep the physical goal across ordinary sensor rates."""
from dataclasses import replace

import pytest

from plugins.navi import dwa, local_path, policy
from plugins.navi.odom import VelocityTimeline
from plugins.navi.track import TargetObservation
from test_navi_dwa_publish import acquired_scene, advance_snapshot, observation_card


def repair_case(monkeypatch, *, moving=False, switch_side=False, body=True, incumbent_failure="footprint_collision"):
    card, packets, clock, snapshot = observation_card(monkeypatch, body=body, live_target=True)
    snapshot[0][2]["velocity_timeline"] = VelocityTimeline().insert((1000, 1000, (.10, 0., 0.)), gap_ms=250)
    assert card._stage_command(card.next_command(), card._output_epoch)
    state = card._state
    basis = state.route_commitment
    original = state.committed_route
    select = policy._dwa_detour

    def failed_incumbent(depth, config, active, route, *args, **kwargs):
        incumbent = kwargs.get("follow_published") and not kwargs.get("recovery")
        constraint = kwargs.get("side_constraint")
        if incumbent and switch_side:
            # Every alternative is still checked by the real selector and writer.
            scan = active.active_scan
            free = ~scan.observed_grid()[1] & (local_path.FORWARD >= -.30)
            view = scan.views[-1]
            scan.views[-1] = (*view[:2], free, *view[3:])
        if incumbent or (switch_side and constraint is not None and constraint[-1] == basis.side):
            active.dwa_trace.setdefault("attempts", []).append(dict(
                reason="no_admissible_candidates", committed_search_complete=True,
                uncovered_families=[], rejected={incumbent_failure if incumbent else "footprint_collision": 1}))
            active.dwa_trace["fallback_reason"] = "no_admissible_candidates"
            return None
        return select(depth, config, active, route, *args, **kwargs)

    monkeypatch.setattr(policy, "_dwa_detour", failed_incumbent)

    def frame(stamp, *, receipt_timed=False, stale=False, **depth_fields):
        # Keep the feedback stream independent of the camera rate.
        for tick in range(clock[0] + 50, stamp + 1, 50):
            advance_snapshot(snapshot, clock, tick, vx=.10 if moving else 0., record_speed=True)
            odom = snapshot[0][2]
            odom["velocity_timeline"] = odom["velocity_timeline"].insert(
                (tick, tick, (odom["vx"], odom["vy"], odom["wz"])), gap_ms=250)
        objects, depth, odom, _ = snapshot[0]
        observed = stamp - 500 if stale else stamp
        objects = dict(objects, timestamp=observed / 1000)
        depth = dict(depth, frame_id=observed, source_stamp_ns=observed * 10**6,
                     capture_ms=None if receipt_timed else observed,
                     receipt_timed=receipt_timed, source_key=("synthetic-camera", 1))
        depth.update(depth_fields)
        if receipt_timed:
            if not depth.get("source_stamp_ns"):
                objects.pop("source_stamp_ns", None)
                depth["receipt_sequence"] = observed
            pair = TargetObservation(objects, depth, None, depth["source_key"], observed,
                                     receipt_associated=not depth.get("source_stamp_ns"))
            snapshot[0] = objects, dict(depth, target_observation=pair), odom, observed
        else:
            snapshot[0] = acquired_scene(objects, depth, odom, observed)
        return card.next_command()

    return card, packets, clock, snapshot, basis, original, frame


def test_no_progress_on_committed_route_replans_on_the_same_side(monkeypatch):
    card, packets, _, _, basis, _, frame = repair_case(monkeypatch, incumbent_failure="insufficient_progress")
    message = frame(1100)
    acceptance = card._last_decision.dwa_acceptance
    assert acceptance is not None and acceptance.repair_parent == basis.route_id
    assert acceptance.repair_side == basis.side
    assert acceptance.motion_guard.check.accepted and acceptance.motion_guard.trace.stopped
    assert card._stage_command(message, card._output_epoch)
    assert any(packets[-1]["values"])


def test_no_progress_alone_cannot_change_the_committed_side(monkeypatch):
    card, _, _, _, basis, _, frame = repair_case(monkeypatch, switch_side=True,
                                                 incumbent_failure="insufficient_progress")
    for stamp in (1100, 1200, 1300):
        assert not any(frame(stamp)["values"])
        assert card._state.route_commitment is basis
        assert not card._state.same_side_failures.samples


@pytest.mark.parametrize("period_ms", [100, 200, 250, 500], ids=["10Hz", "5Hz", "4Hz", "2Hz"])
@pytest.mark.parametrize("receipt_timed", [False, True], ids=["capture", "receipt"])
@pytest.mark.parametrize("moving", [False, True], ids=["stationary", "moving"])
@pytest.mark.parametrize("body", [True, False], ids=["body", "camera"])
def test_same_side_repairs_publish_on_first_current_failure_at_any_camera_rate(
        monkeypatch, period_ms, receipt_timed, moving, body):
    card, packets, _, snapshot, basis, original, frame = repair_case(monkeypatch, moving=moving, body=body)
    before = len(packets)
    frozen_goal = basis.anchor.source_anchor[2]

    message = frame(1000 + period_ms, receipt_timed=receipt_timed)

    acceptance = card._last_decision.dwa_acceptance
    assert acceptance is not None and acceptance.repair_parent == basis.route_id, card._state.dwa_trace
    assert acceptance.repair_side == basis.side
    assert acceptance.motion_guard.measured == ((.10, 0., 0.) if moving else (0., 0., 0.))
    assert acceptance.motion_guard.check.accepted and acceptance.motion_guard.trace.stopped
    assert basis.anchor.source_anchor[2] == frozen_goal
    assert acceptance.motion_guard.goal == pytest.approx(local_path.horizontal_target_in_grid(
        card._config.scan_geometry or card._config.local_geometry, basis.anchor.x, -basis.anchor.y))
    assert dwa.poses_on_route_side(acceptance.motion_guard.trace.body_poses,
                                   acceptance.motion_guard.trace.body_offset, acceptance.motion_guard.repair_constraint)
    assert card._state.goal_anchor is basis.anchor
    assert card._state.committed_route is original
    assert any(message["values"][:2])
    assert card._stage_command(message, card._output_epoch)
    assert len(packets) == before + 1 and packets[-1]["values"] == message["values"]
    assert packets[-1]["stamp_ms"] + packets[-1]["ttl_ms"] <= message["stamp_ms"] + message["ttl_ms"]
    assert card._state.route_commitment.lineage == basis.lineage
    assert card._state.route_commitment.side == basis.side
    if receipt_timed:
        assert snapshot[0][1]["capture_ms"] is None
        assert snapshot[0][1]["target_observation"].capture_ms is None
        assert card._state.tracker.track.measured_point.capture_ms is None


@pytest.mark.parametrize("period_ms", [100, 200, 250, 500], ids=["10Hz", "5Hz", "4Hz", "2Hz"])
@pytest.mark.parametrize("source_stamped", [True, False], ids=["source-stamped", "main-perception"])
def test_side_change_uses_distinct_failures_without_expiring_their_history(monkeypatch, period_ms, source_stamped):
    card, packets, _, _, basis, original, frame = repair_case(monkeypatch, switch_side=True)
    for index in range(1, 4):
        stamp = 1000 + index * period_ms
        message = frame(stamp, receipt_timed=not source_stamped,
                        source_stamp_ns=stamp * 10**6 if source_stamped else None)
        acceptance = card._last_decision.dwa_acceptance
        if index < 3:
            assert not any(message["values"])
            assert card._state.route_commitment is basis
        else:
            assert acceptance is not None and acceptance.repair_parent == basis.route_id
            assert acceptance.repair_side == -basis.side
            assert len(acceptance.repair_evidence) == 3
            assert acceptance.motion_guard.check.accepted and acceptance.motion_guard.trace.stopped
            assert card._stage_command(message, card._output_epoch)
            assert packets[-1]["values"] == message["values"] and any(message["values"])
            if period_ms >= 250:
                assert packets[-1]["stamp_ms"] >= acceptance.repair_evidence[0][1]
            assert card._state.route_commitment.lineage == basis.lineage
            assert card._state.route_commitment.side == -basis.side
            assert card._state.goal_anchor is basis.anchor


@pytest.mark.parametrize("changed", ["obstacle", "expiry", "target", "goal", "cancel", "retired"])
def test_selected_repair_keeps_geometry_until_next_plan_but_obeys_transport_ownership(monkeypatch, changed):
    card, packets, clock, snapshot, basis, original, frame = repair_case(monkeypatch, moving=True)
    message = frame(1100)
    acceptance = card._last_decision.dwa_acceptance
    assert acceptance is not None and acceptance.repair_parent == basis.route_id
    before = len(packets)
    epoch = card._output_epoch
    if changed == "obstacle":
        advance_snapshot(snapshot, clock, 1150, vx=.10, record_speed=True)
        snapshot[0][1]["source_stamp_ns"] = 1150 * 10**6
        odom = snapshot[0][2]
        odom["velocity_timeline"] = odom["velocity_timeline"].insert((1150, 1150, (.10, 0., 0.)), gap_ms=250)
        image = snapshot[0][1]["map"].copy()
        image[:] = .06
        snapshot[0][1]["map"] = image
    elif changed == "expiry":
        clock[0] = message["stamp_ms"] + message["ttl_ms"]
    elif changed == "target":
        card._state.tracker.track.generation += 1
    elif changed == "goal":
        card._state.goal_anchor = replace(basis.anchor, x=basis.anchor.x + 1.)
    elif changed == "cancel":
        card._halt(True)
    elif changed == "retired":
        card._superseded_pair_revisions.add(card._state.tracker.track.measured_point.revision)

    card._stage_command(message, epoch)

    if changed in ("expiry", "cancel", "goal"):
        assert not any(any(packet["values"]) for packet in packets[before:])
    else:
        packet, = packets[before:]
        assert packet["values"] == message["values"]
        assert packet["obs_stamp_ms"] == message["obs_stamp_ms"]
        assert packet["stamp_ms"] + packet["ttl_ms"] <= message["stamp_ms"] + message["ttl_ms"]
        assert card._state.route_commitment.lineage == basis.lineage
        assert card._state.route_commitment.side == basis.side
    if changed in ("expiry", "goal"):
        assert card._state.committed_route is original
        assert card._state.route_commitment is basis
    if changed == "obstacle":
        # Sensor callbacks cannot rewrite an accepted command. The next
        # planning tick consumes the obstacle and selects a hold.
        following = card.next_command()
        assert following is not None and not any(following["values"])
        card._stage_command(following, card._output_epoch)
        assert not any(packets[-1]["values"])


@pytest.mark.parametrize("invalid", ["expired", "dynamic_mount"])
def test_receipt_repair_requires_current_data_and_fixed_camera_rules(monkeypatch, invalid):
    card, _, _, _, basis, original, frame = repair_case(monkeypatch, moving=True)
    fields = ({"body_mount_required": True,
               "body_from_optical": card._config.scan_geometry.base_from_optical}
              if invalid == "dynamic_mount" else {})
    if invalid == "dynamic_mount":
        card._state.use_body_mount = True
    message = frame(1600 if invalid == "expired" else 1100,
                    receipt_timed=True, stale=invalid == "expired", **fields)

    assert not any(message["values"])
    assert card._last_decision.dwa_acceptance is None
    assert card._state.committed_route is original
    assert card._state.route_commitment is basis


@pytest.mark.parametrize("source_stamped", [True, False], ids=["source-stamped", "main-perception"])
def test_failure_history_keeps_counts_but_rejects_replayed_retired_and_changed_sources(source_stamped):
    evidence = policy.RepairEvidence()
    tokens = [object() for _ in range(5)]

    def record(index, stamp, **fields):
        depth = dict(source_key=("camera", 1), source_stamp_ns=stamp * 10**6 if source_stamped else None,
                     frame_id=stamp, capture_ms=None, receipt_timed=True, control_ms=stamp)
        depth.update(fields)
        return evidence.record(depth, 500, tokens[index], stamp + 500)

    assert [record(i, 1000 + i * 500) for i in range(3)] == [1, 2, 3]
    original = evidence.samples
    assert record(2, 2000) == 3 and evidence.samples == original
    assert record(0, 1000) == 3 and evidence.samples == original
    assert record(3, 2500, superseded_target_revisions=(tokens[0], tokens[2])) == 2
    assert all(sample[2] not in (tokens[0], tokens[2]) for sample in evidence.samples)
    assert record(4, 3000, source_key=("camera", 2)) == 1
    assert record(4, 3000, control_ms=3500) == 0
