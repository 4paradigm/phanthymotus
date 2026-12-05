import numpy as np
import pytest

from plugins.navi import policy


@pytest.mark.parametrize("lost", ["reused", "absent", "older", "receipt_only"])
def test_front_hold_stays_live_only_while_new_depth_confirms_the_obstacle(lost):
    config = policy.Config(reactive_experiment=True, reactive_intrinsics=(80, 40., 39.5),
                           half_width_m=.2, reactive_rear_m=.46, obstacle_stop_m=.60,
                           front_hold_escape_s=None)
    state = policy.State(target="person")

    def step(stamp, clearance, source=True):
        depth = None if clearance is None else {"source_ms": stamp, "map": np.full((60, 80), clearance)}
        if depth is not None and not source:
            depth["received_ms"] = depth.pop("source_ms")
        return policy.step(detections={"objects": []}, depth=depth, odom=None,
                           config=config, state=state, dt=.1)

    assert step(100, .55).values == [0.] * 6
    for tick in range(1, 150):
        # A 2.5 Hz camera feeds a 10 Hz timer, with identical depths of distinct frames.
        decision = step(100 + tick // 4 * 400, .55)
        assert decision.status == policy.AVOIDING and decision.values is None
    if lost == "reused":
        # A new observation beyond the 0.63 m restart distance releases the hold.
        resumed = step(15200, .8)
        assert resumed.status == policy.SEARCHING and resumed.values[5] != 0.
        assert step(15300, .55).values == [0.] * 6
    for index in range(110):
        stamp = {"receipt_only": 15300 + index * 100, "reused": 15300}.get(lost, 100)
        stale = step(stamp, None if lost == "absent" else .55, source=lost != "receipt_only")
    assert stale.status == policy.FAILED


def test_front_hold_times_out_when_target_remains_lost_beyond_front_hold_timeout():
    """A front obstacle hold with fresh depth must still fail after front_hold_timeout_s
    when the target is lost, preventing indefinite deadlock in a static corner.
    """
    config = policy.Config(reactive_experiment=True, reactive_intrinsics=(80, 40., 39.5),
                           half_width_m=.2, reactive_rear_m=.46, obstacle_stop_m=.60,
                           front_hold_timeout_s=20.0)
    state = policy.State(target="person")

    def step(stamp):
        return policy.step(detections={"objects": []},
                           depth={"source_ms": stamp, "map": np.full((60, 80), .35)},
                           odom=None, config=config, state=state, dt=.1)

    assert step(100).values == [0.] * 6
    last = None
    for tick in range(1, 210):
        last = step(100 + tick * 100)
        if last.status == policy.FAILED:
            break
    assert last is not None and last.status == policy.FAILED


def test_front_hold_escapes_toward_open_side_after_hold_delay():
    """After holding stationary for front_hold_escape_s with target lost and
    safe turning clearance, pivot in place toward the more open side (right)
    until front clearance opens beyond 0.63 m.
    """
    config = policy.Config(reactive_experiment=True, reactive_intrinsics=(80, 40., 39.5),
                           half_width_m=.2, reactive_rear_m=.46, obstacle_stop_m=.60,
                           front_hold_escape_s=2.5, floor_wz=0.25)
    state = policy.State(target="person")
    # Wall close on left/center (0.45 m), open corridor on right (2.5 m)
    dm = np.full((60, 80), 2.5)
    dm[:, :45] = 0.45

    def step(stamp, depth_map=dm):
        return policy.step(detections={"objects": []},
                           depth={"source_ms": stamp, "map": depth_map},
                           odom={"vx": 0., "vy": 0., "wz": 0.}, config=config, state=state, dt=.1)

    assert step(100).values == [0.] * 6
    # During the initial 2.5 s hold, stays stationary (values is None)
    for tick in range(1, 26):
        d = step(100 + tick * 100)
        assert d.values is None and d.status == policy.AVOIDING
    # Once hold reaches front_hold_escape_s (2.5 s), pivots RIGHT (wz < 0) toward open corridor
    escaped = step(100 + 26 * 100)
    assert escaped.values is not None and escaped.values[0] == 0.0 and escaped.values[5] < -0.25
    # Once front clears (> 0.63 m), hold releases cleanly
    cleared = step(100 + 27 * 100, np.full((60, 80), 2.5))
    assert state.recovery_stop_ms is None and cleared.status == policy.SEARCHING


def test_front_hold_escapes_smoothly_when_depth_is_slower_than_control_loop():
    """With 5 Hz depth feeding a 10 Hz control loop (repeated source_ms on
    inter-frame ticks), front_hold_for_s must accumulate without resetting,
    trigger front_hold_escape_s=2.5 s within ~2.6 s, and keep publishing the
    escape pivot smoothly across repeated-stamp ticks until front clears.
    """
    config = policy.Config(reactive_experiment=True, reactive_intrinsics=(80, 40., 39.5),
                           half_width_m=.2, reactive_rear_m=.46, obstacle_stop_m=.60,
                           front_hold_escape_s=2.5, floor_wz=0.25)
    state = policy.State(target="person")
    # Wall close on left/center (0.50 m), open corridor on right (2.5 m)
    dm = np.full((60, 80), 2.5)
    dm[:, :45] = 0.50

    def step(stamp, depth_map=dm):
        return policy.step(detections={"objects": []},
                           depth={"source_ms": stamp, "map": depth_map},
                           odom={"vx": 0., "vy": 0., "wz": 0.}, config=config, state=state, dt=.1)

    assert step(100).values == [0.] * 6
    # 5 Hz depth (new stamp every 200 ms) at 10 Hz control ticks
    escaped_tick = None
    for tick in range(1, 30):
        stamp = 100 + (tick // 2) * 200
        d = step(stamp)
        if d.values is not None and abs(d.values[5]) > 0.25:
            escaped_tick = tick
            break
    assert escaped_tick is not None and escaped_tick <= 27
    # Subsequent ticks (both repeated-stamp and new-stamp) must keep pivoting
    # continuously without dropping back to None ("等待新的正前净空").
    last_stamp = 100 + (escaped_tick // 2) * 200
    for extra in range(1, 7):
        tick = escaped_tick + extra
        stamp = 100 + (tick // 2) * 200
        last_stamp = stamp
        d = step(stamp)
        assert d.values is not None and d.values[0] == 0.0 and d.values[5] < -0.25
        assert "脱困" in d.reason
    # Once front clears on a newer depth frame, hold releases cleanly
    cleared = step(last_stamp + 200, np.full((60, 80), 2.5))
    assert state.recovery_stop_ms is None and cleared.status == policy.SEARCHING


def test_front_hold_with_stale_depth_does_not_blind_pivot_and_hits_idle_timeout():
    """When depth stops updating altogether (constant source_ms), even with
    turning_clear=True and front_hold_escape_s=2.5 s, the robot must not
    blind-pivot on stale depth and must fail on idle_timeout_s.
    """
    config = policy.Config(reactive_experiment=True, reactive_intrinsics=(80, 40., 39.5),
                           half_width_m=.2, reactive_rear_m=.46, obstacle_stop_m=.60,
                           front_hold_escape_s=2.5, idle_timeout_s=10.0, floor_wz=0.25)
    state = policy.State(target="person")
    dm = np.full((60, 80), 2.5)
    dm[:, :45] = 0.50

    assert policy.step(detections={"objects": []}, depth={"source_ms": 100, "map": dm},
                       odom={"vx": 0., "vy": 0., "wz": 0.}, config=config, state=state, dt=.1).values == [0.] * 6
    last = None
    for _ in range(110):
        last = policy.step(detections={"objects": []}, depth={"source_ms": 100, "map": dm},
                           odom={"vx": 0., "vy": 0., "wz": 0.}, config=config, state=state, dt=.1)
        assert "脱困" not in last.reason
        if last.status == policy.FAILED:
            break
        assert last.values is None
    assert last is not None and last.status == policy.FAILED


def test_front_hold_escape_clears_stale_target_heading_and_searches_in_escape_direction():
    """Once an active front-hold escape pivot clears the obstacle, stale
    reactive.target_heading (pointing back into the glass-door handle) must be
    cleared and last_seen_side updated to the escape direction so Navi does not
    whip back into the obstacle in a pendulum loop.
    """
    config = policy.Config(reactive_experiment=True, reactive_intrinsics=(80, 40., 39.5),
                           half_width_m=.2, reactive_rear_m=.46, obstacle_stop_m=.60,
                           front_hold_escape_s=2.5, floor_wz=0.25)
    state = policy.State(target="person", last_seen_side=-1.0, recovery_stop_ms=50)
    state.reactive.target_heading = -0.8
    state.reactive.remaining = 0.0
    state.reactive.side = -1
    # Obstacle on right/center (0.50 m), open on left (2.5 m) -> escape pivots LEFT (+1)
    dm = np.full((60, 80), 2.5)
    dm[:, 35:] = 0.50

    def step(stamp, depth_map=dm):
        return policy.step(detections={"objects": []},
                           depth={"source_ms": stamp, "map": depth_map},
                           odom={"vx": 0., "vy": 0., "wz": 0.}, config=config, state=state, dt=.1)

    assert step(100).values is None
    escaped = None
    last_stamp = 100
    for tick in range(1, 30):
        last_stamp = 100 + tick * 100
        d = step(last_stamp)
        if d.values is not None and d.values[5] > 0.25 and "脱困" in d.reason:
            escaped = d
            break
    assert escaped is not None and state.front_hold_escape_side == 1
    # Front clears on next frame -> stale target_heading cleared, searches LEFT (+1)
    cleared = step(last_stamp + 100, np.full((60, 80), 2.5))
    assert state.recovery_stop_ms is None
    assert state.front_hold_escape_side == 0
    assert state.reactive.target_heading is None
    assert state.reactive.remaining == 0.0
    assert state.reactive.side == 0
    assert state.last_seen_side == -1.0
    assert cleared.status == policy.SEARCHING and cleared.values[5] > 0.0


def test_live_target_releases_recovery_stop_latch_instead_of_deadlocking():
    """Once the target person is re-acquired (live), a latched recovery_stop_ms
    from blind turn-back must release back to reactive.command instead of
    deadlocking forever in '等待新的正前净空'.
    """
    config = policy.Config(half_width_m=0.30, obstacle_stop_m=0.60,
                           half_fov_rad=0.576)
    state = policy.State(target="person")
    # Confirm target first, then latch recovery_stop_ms as if from blind turn-back
    dm_open = np.full((60, 80), 3.0, dtype=np.float32)
    person = [{"name": "person", "confidence": 0.9, "position": [0.52, 0.50],
               "bbox_norm": [0.42, 0.25, 0.62, 0.85]}]
    for i in range(4):
        policy.step(detections={"timestamp": 1.0 + i * 0.1, "objects": person},
                    depth={"source_ms": 1000 + i * 100, "map": dm_open},
                    odom={"vx": 0., "vy": 0., "wz": 0.}, config=config, state=state, dt=.1)
    assert state.tracker.track is not None and state.tracker.track.observed

    state.recovery_stop_ms = 1300
    state.reactive.target_heading = -0.3
    # Left doorframe grazes the left edge of the corridor while the right doorway is open
    dm_door = np.full((60, 80), 3.0, dtype=np.float32)
    dm_door[:, :20] = 0.55
    decision = policy.step(detections={"timestamp": 1.4, "objects": person},
                           depth={"source_ms": 1400, "map": dm_door},
                           odom={"vx": 0., "vy": 0., "wz": 0.}, config=config, state=state, dt=.1)
    assert state.recovery_stop_ms is None
    assert decision.values is not None
    assert "等待新的正前净空" not in decision.reason


