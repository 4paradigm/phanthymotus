import numpy as np
import pytest

from plugins.navi import policy


@pytest.mark.parametrize("lost", ["reused", "absent", "older", "receipt_only"])
def test_front_hold_stays_live_only_while_new_depth_confirms_the_obstacle(lost):
    config = policy.Config(reactive_experiment=True, reactive_intrinsics=(80, 40., 39.5),
                           half_width_m=.2, reactive_rear_m=.46, obstacle_stop_m=.60)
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
