import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from plugins.navi import policy, reactive


def person(hue, position, *, confidence=.92, bbox_norm=None):
    obj = {"name": "person", "confidence": confidence, "position": [position, 0.], "color": hue}
    if bbox_norm is not None:
        obj["bbox_norm"] = bbox_norm
    return obj


def test_lone_original_person_is_reacquired_after_detour_odometry_drift():
    config = policy.Config(reactive_experiment=True, reactive_intrinsics=(80, 40., 39.5),
                           strict_person_identity=True, half_fov_rad=.79)
    state = policy.State(target="person")
    tick = 0

    def step(objects, distance, vx=0., wz=0.):
        nonlocal tick
        tick += 1
        return policy.step(detections={"timestamp": tick * .1, "objects": objects},
                           depth={"map": np.full((60, 80), distance)},
                           odom={"vx": vx, "vy": 0., "wz": wz}, config=config, state=state, dt=.1)

    initial = person("lime", 0., bbox_norm=[.46, .2, .54, .8])
    for _ in range(config.confirm_hits + 1):
        step([initial], 3.5)
    assert state.tracker.track and state.tracker.track.observed
    state.reactive.target_heading = 0.
    state.reactive.target_hue = "lime"
    # Detour motion accumulates ~2.4 m travel and ~1.9 rad rotation while hidden.
    for _ in range(50):
        step([], 3.0, vx=.25, wz=.20)
    for _ in range(45):
        step([], 3.0, vx=.25, wz=-.20)
    assert state.tracker.track is None
    # Simulate ~1.1 m / +0.84 rad odom drift on last_measured_point.
    state.tracker.last_measured_point = np.array([.89, 1.00])
    returning = person("lime", 0., bbox_norm=[.41, .2, .59, .8])
    # Multiple people must still not relax the gate.
    for _ in range(config.confirm_hits):
        step([returning, person("lime", .4, bbox_norm=[.61, .2, .79, .8])], 1.5)
    assert state.tracker.track is None
    # Lone original person straight ahead with matching hue is reacquired.
    for _ in range(config.confirm_hits):
        step([returning], 1.5)
    assert state.tracker.track and state.tracker.track.observed


def test_narrow_neutral_decoy_cannot_hijack_confirmed_coloured_person():
    config = policy.Config(reactive_experiment=True, reactive_intrinsics=(80, 40., 39.5),
                           strict_person_identity=True, half_fov_rad=.79)
    state = policy.State(target="person")
    tick = 0

    def step(objects, distance):
        nonlocal tick
        tick += 1
        return policy.step(detections={"timestamp": tick * .1, "objects": objects},
                           depth={"map": np.full((60, 80), distance)},
                           odom={"vx": 0., "vy": 0., "wz": 0.}, config=config, state=state, dt=.1)

    real = person("lime", 0., bbox_norm=[.44, .2, .56, .8])
    for _ in range(2 * config.confirm_hits):
        step([real], 2.5)
    assert state.tracker.track and state.tracker.track.observed
    # Narrow neutral humanoid robot (sw=0.132 vs real sw=0.300) near the target.
    decoy = person("neutral", .05, confidence=.76, bbox_norm=[.495, .3, .555, .7])
    # 1. Must not hijack an active confirmed track in one frame.
    step([decoy], 2.2)
    assert not (state.tracker.track and state.tracker.track.observed
                and state.tracker.matched_object == decoy)
    # 2. Must not hijack during reacquisition either.
    for _ in range(15):
        step([], 3.0)
    assert state.tracker.track is None
    for _ in range(config.confirm_hits + 1):
        step([decoy], 2.2)
    assert state.tracker.track is None
    # 3. Same-width neutral (e.g. real person in dim light) can still reacquire.
    dim_real = person("neutral", 0., bbox_norm=[.44, .2, .56, .8])
    for _ in range(config.confirm_hits):
        step([dim_real], 2.5)
    assert state.tracker.track and state.tracker.track.observed


def test_steep_side_wall_does_not_tilt_detour_axis():
    # A steep side wall/doorframe (slope ~ 1.34, ~53 deg) alongside an obstacle
    # must not tilt state.axis into the wall and keep the detour locked.
    r = np.linspace(-.40, -.15, 10)
    f = 1.10 + 1.34 * (r + .25)
    points = np.column_stack([f, r])
    state = reactive.Avoidance()
    reactive.command(
        points, 0., 2.5, state,
        front=0., rear=.46, half_width=.20, margin=.02,
        speed=.30, yaw_limit=.80, braking=.45, hold=.25,
        forward_floor=.08, yaw_floor=.08, standstill_floor=.15,
        yaw_gain=1.0, measured=(0., 0., 0.), dt=.1, forward_stop=.60,
        target_observed=True,
    )
    assert state.edge is not None
    assert state.axis == 0.



@pytest.mark.parametrize("source_ms,near,other_person,right,expected_match", [
    (10_400, 1.80, False, .57, True),   # Reused depth source.
    (10_450, 1.80, False, .57, False),  # Independent depth, even if delayed.
    (10_400,  .55, False, .57, False),  # A return within stopping distance.
    (10_400, 1.80, False, .68, False),  # A nearer, wider person can overlap the old box.
    (10_400, 1.80, True, .57, False),   # Identity is ambiguous.
])
def test_moving_person_box_on_old_depth(source_ms, near, other_person, right, expected_match):
    config = policy.Config(reactive_experiment=True)
    tracker = policy.State(target="person").tracker
    # At depth exposure the person was left of the foreground surface.
    image = np.full((80, 120), near)
    image[:, :60] = 3.
    prior = person("yellow", -.10, bbox_norm=[.40, .2, .50, .8])
    last = person("yellow", -.04, bbox_norm=[.43, .2, .53, .8])
    moved = person("yellow", .47 + right - 1., bbox_norm=[.47, .2, right, .8])

    def observe(stamp, obj, frame_ms, *others):
        return tracker.step(detections={"timestamp": stamp, "objects": [obj, *others]},
                            depth={"map": image, "source_ms": frame_ms}, target="person",
                            config=config, ego=(0., 0., 0.), dt=.1)

    for i in range(5):
        observe(10. + i * .1, prior, 10_000 + i * 100)
    observe(10.9, last, 10_400)
    assert tracker.track.observed
    anchor = tracker.last_measured_point.copy()
    others = [person("yellow", .9, bbox_norm=[.90, .2, .99, .8])] if other_person else []
    observe(11.1, moved, source_ms, *others)
    assert tracker.track.observed == expected_match
    if expected_match:
        assert tracker.matched_object is moved
    np.testing.assert_allclose(tracker.last_measured_point, anchor)
    # The same pixels in a timely frame are independent contrary evidence.
    observe(11.2, moved, 11_200)
    assert not tracker.track.observed


def test_bearing_from_reused_depth_cannot_confirm_arrival():
    config = policy.Config(reactive_experiment=True, stop_distance_m=.8)
    state = policy.State(target="person")
    image = np.full((80, 120), 2.5)
    image[:, :60] = .82
    prior = person("yellow", -.10, bbox_norm=[.40, .2, .50, .8])
    moved = person("yellow", .04, bbox_norm=[.47, .2, .57, .8])
    # Start tracking the close person before asking the arrival policy to decide.
    for i in range(5):
        state.tracker.step(detections={"timestamp": 10. + i * .1, "objects": [prior]},
                           depth={"map": image, "source_ms": 10_000 + i * 100},
                           target="person", config=config, ego=(0., 0., 0.), dt=.1)
    decision = policy.step(detections={"timestamp": 11.1, "objects": [moved]},
                           depth={"map": image, "source_ms": 10_400}, odom=None,
                           config=config, state=state, dt=.1)
    assert state.tracker.track.observed
    assert decision.status != policy.ARRIVED


@pytest.mark.parametrize("passing_door", [False, True])
def test_old_depth_cannot_reconfirm_a_person_during_a_committed_pass(passing_door):
    config = policy.Config(reactive_experiment=True)
    state = policy.State(target="person")
    image = np.full((80, 120), 1.8)
    image[:, :60] = 3.
    prior = person("yellow", -.10, bbox_norm=[.40, .2, .50, .8])
    moved = person("yellow", .04, bbox_norm=[.47, .2, .57, .8])
    for i in range(5):
        state.tracker.step(detections={"timestamp": 10. + i * .1, "objects": [prior]},
                           depth={"map": image, "source_ms": 10_000 + i * 100},
                           target="person", config=config, ego=(0., 0., 0.), dt=.1)
    if passing_door:
        state.reactive.opening = (.5, .0, .85)
    else:
        state.reactive.edge = (-.44, .47)
        state.reactive.side = -1
        state.reactive.target_heading = -.21
    policy.step(detections={"timestamp": 11.1, "objects": [moved]},
                depth={"map": image, "source_ms": 10_400}, odom=None,
                config=config, state=state, dt=.1)
    assert not state.tracker.track.observed
