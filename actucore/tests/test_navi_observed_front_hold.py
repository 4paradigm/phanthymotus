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
