import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from plugins.navi import policy


def person(hue, position):
    return {"name": "person", "confidence": .92, "position": [position, 0.], "color": hue}


def test_original_person_can_return_in_another_previously_observed_hue():
    config = policy.Config(reactive_experiment=True, half_fov_rad=.576)
    state = policy.State(target="person")
    depth = {"map": np.full((60, 80), 2.35)}
    green = person("green", -.55)
    teal = person("teal", -.55)
    tick = 0

    def step(objects):
        nonlocal tick
        tick += 1
        return policy.step(detections={"objects": objects, "timestamp": tick}, depth=depth,
                           odom={"vx": 0., "vy": 0., "wz": 0.}, config=config, state=state, dt=.1)

    for obj in [green] * (2 * config.confirm_hits) + [teal] * config.confirm_hits:
        step([obj, person("cyan", .85)])
    assert state.tracker.track.observed and state.tracker.track.hue == "teal"
    state.reactive.target_heading = 0.
    state.reactive.target_hue = "teal"
    for _ in range(20):
        step([])
    assert state.tracker.track is None

    for objects in ([person("cyan", -.55)], [person("green", .90)], [green, teal]):
        for _ in range(config.confirm_hits):
            step(objects)
        assert state.tracker.track is None
    step([green])
    step([green, teal])
    for _ in range(config.confirm_hits - 1):
        result = step([green])
        assert result.values[0] == 0.
    result = step([green])
    assert state.tracker.track.observed and state.tracker.track.hue == "green"
    assert result.values[0] > 0.


def test_lost_target_search_uses_confirmed_bearing_even_when_its_depth_pair_was_missing():
    config = policy.Config(reactive_experiment=True, reactive_intrinsics=(80, 40., 39.5),
                           reactive_vertical_intrinsics=(60, 40., 29.5), half_width_m=.20,
                           reactive_rear_m=.46)
    state = policy.State(target="person")
    frame = np.full((60, 80), 3.)
    mount = np.array([[0., 0., 1., .1], [-1., 0., 0., 0.],
                      [0., -1., 0., 1.], [0., 0., 0., 1.]])
    valid = {"map": frame, "body_from_optical": mount}

    def step(tick, objects, depth, wz=0.):
        return policy.step(detections={"objects": objects, "timestamp": tick}, depth=depth,
                           odom={"vx": 0., "vy": 0., "wz": wz}, config=config, state=state, dt=.1)

    assert step(0, [], valid).values is None
    for index in range(config.confirm_hits):
        assert step(1 + index, [person("teal", -.05)],
                    {"map": frame, "body_mount_required": True}).values is None
    assert state.tracker.track.observed
    result = step(5, [], valid)
    assert result.status == policy.SEARCHING and result.values[:5] == [0.] * 5
    assert result.values[5] > 0.
    obstacle = frame.copy()
    obstacle[:, 30:50] = .18
    assert step(6, [], {"map": obstacle, "body_from_optical": mount}).values is None
    # Turning back across the last bearing is enough to inspect that side
    # of the old field of view. Do not carry on turning indefinitely.
    for index in range(7, 46):
        result = step(index, [], valid, 1.)
    assert result.values is None


def test_returned_to_saved_heading_continues_searching_for_the_hidden_original():
    config = policy.Config(reactive_experiment=True, reactive_intrinsics=(80, 40., 39.5),
                           reactive_vertical_intrinsics=(60, 40., 29.5))
    state = policy.State(target="person")
    state.reactive.body_projection = True
    state.reactive.target_heading = .02
    state.reactive.last_target_yaw = -.23
    state.last_seen_side = 1.
    mount = np.array([[0., 0., 1., .1], [-1., 0., 0., 0.],
                      [0., -1., 0., 1.], [0., 0., 0., 1.]])
    result = policy.step(detections={"objects": []},
                         depth={"map": np.full((60, 80), 3.), "body_from_optical": mount},
                         odom=None, config=config, state=state, dt=.1)
    assert result.status == policy.SEARCHING and result.values[:5] == [0.] * 5
    assert result.values[5] < 0.


def test_tail_clear_hands_back_to_confirmed_person_at_current_bearing():
    config = policy.Config(reactive_experiment=True)
    state = policy.State(target="person")
    for index in range(config.confirm_hits):
        policy.step(detections={"objects": [person("green", -.23)], "timestamp": index},
                    depth={"map": np.full((60, 80), 2.4)}, odom=None,
                    config=config, state=state, dt=.1)
    state.reactive.target_heading = -.47
    state.reactive.target_hue = "green"
    result = policy.step(detections={"objects": [person("green", -.23)], "timestamp": 10},
                         depth={"map": np.full((60, 80), 2.4)}, odom=None,
                         config=config, state=state, dt=.1)
    assert state.reactive.target_heading is None and result.values[0] > 0.
    assert result.values[5] > 0.


def test_target_lost_after_initial_confirmation_keeps_its_identity_without_a_detour():
    config = policy.Config(reactive_experiment=True)
    state = policy.State(target="person")
    objects = ([[person("green", -.23)]] * config.confirm_hits + [[]] * 20
               + [[person("yellow", -.23)]] * config.confirm_hits)
    for index, frame in enumerate(objects):
        policy.step(detections={"objects": frame, "timestamp": index},
                    depth={"map": np.full((60, 80), 2.4)}, odom={"vx": 0., "vy": 0., "wz": 0.},
                    config=config, state=state, dt=.1)
    assert state.tracker.track is None


@pytest.mark.parametrize("side", [-1., 1.])
def test_measured_original_is_recovered_after_lateral_parallax_and_rotation(side):
    config = policy.Config(reactive_experiment=True, half_fov_rad=.70)
    state = policy.State(target="person")
    tick = 0

    def step(objects, distance, vy=0., wz=0.):
        nonlocal tick
        tick += 1
        return policy.step(detections={"objects": objects, "timestamp": tick},
                           depth={"map": np.full((60, 80), distance)},
                           odom={"vx": 0., "vy": vy, "wz": wz}, config=config, state=state, dt=.1)

    for _ in range(2 * config.confirm_hits):
        step([person("green", 0.)], 2.)
    state.reactive.target_heading = 0.
    state.reactive.target_hue = "green"
    for _ in range(20):
        step([], 4., vy=side * .65)
    step([], 4., wz=-side)
    assert state.tracker.track is None

    bearing = side * (math.atan2(1.3, 2.) - .1)
    original = person("green", bearing / config.half_fov_rad)
    for _ in range(config.confirm_hits):
        step([original], 5.)
    assert state.tracker.track is None
    for _ in range(config.confirm_hits):
        step([original], math.hypot(1.3, 2.))
    assert state.tracker.track and state.tracker.track.observed
    assert state.tracker.track.bearing_rad == pytest.approx(bearing, abs=.03)


def test_same_colour_at_different_depth_cannot_replace_the_original_or_block_it():
    config = policy.Config(reactive_experiment=True, half_fov_rad=.7)
    state = policy.State(target="person")
    tick = 0
    original = person("teal", -.14)
    other = person("teal", .14)
    frame = np.full((60, 80), 2.4)
    frame[:, 40:] = 5.

    def step(objects):
        nonlocal tick
        tick += 1
        return policy.step(detections={"objects": objects, "timestamp": tick}, depth={"map": frame},
                           odom={"vx": 0., "vy": 0., "wz": 0.}, config=config, state=state, dt=.1)

    for _ in range(config.confirm_hits):
        step([original])
    for _ in range(20):
        step([])
    for _ in range(config.confirm_hits):
        step([other])
    assert state.tracker.track is None
    for _ in range(config.confirm_hits):
        step([other, original])
    assert state.tracker.track.observed and state.tracker.matched_object == original


def test_torso_range_keeps_foreground_out_of_person_identity_and_arrival():
    config = policy.Config(reactive_experiment=True, stop_distance_m=.60, stop_tolerance_m=.05)
    state = policy.State(target="person")
    original = dict(person("green", 0.), bbox_norm=[.3, .1, .7, .9])
    frame = np.full((60, 80), 3.)
    frame[6:54, 24:56] = .71
    frame[37:54, 24:56] = .594
    for tick in range(config.confirm_hits):
        result = policy.step(detections={"objects": [original], "timestamp": tick},
                             depth={"map": frame}, odom=None, config=config, state=state, dt=.1)
    assert policy.target_distance(original, {"map": frame}, config) == pytest.approx(.594)
    assert state.tracker.track.range_m == pytest.approx(.71, abs=.01)
    assert not state.arrived and result.values[0] == 0.


def test_person_who_walked_during_occlusion_needs_consistent_measured_width():
    config = policy.Config(reactive_experiment=True, half_fov_rad=.7)
    state = policy.State(target="person")
    tick = 0

    def step(obj, distance):
        nonlocal tick
        tick += 1
        return policy.step(detections={"objects": [obj] if obj else [], "timestamp": tick},
                           depth={"map": np.full((60, 80), distance)},
                           odom={"vx": 0., "vy": 0., "wz": 0.}, config=config, state=state, dt=.1)

    original = dict(person("green", 0.), bbox_norm=[.4, .2, .6, .8])
    for _ in range(2 * config.confirm_hits):
        step(original, 2.4)
    for _ in range(20):
        step(None, 4.)
    for _ in range(config.confirm_hits):
        step(original, 3.5)  # Same image width at this range means a wider physical object.
    assert state.tracker.track is None
    for _ in range(config.confirm_hits):
        step(dict(original, bbox_norm=[.431, .3, .569, .7]), 3.5)
    assert state.tracker.track and state.tracker.track.observed


@pytest.mark.parametrize("with_capture_stamp", [True, False])
def test_detour_uses_the_original_person_box_nearest_the_depth_time(with_capture_stamp):
    from plugins.navi.track import Tracker

    tracker = Tracker()
    config = policy.Config(reactive_experiment=True)
    depth = {"map": np.full((60, 80), 2.)}
    boxes = []
    for i in range(config.confirm_hits + 3):
        obj = dict(person("green", .01 * i), bbox_norm=[.3 + .005 * i, .2, .6 + .005 * i, .8])
        boxes.append(obj)
        measured_ms = 100_000 + 100 * i
        payload = {"timestamp": measured_ms / 1000. + (.7 if with_capture_stamp else 0.), "objects": [obj]}
        if with_capture_stamp:
            payload.update(capture_stamp_ns=measured_ms * 1_000_000, capture_frame_id="head_color")
        tracker.step(detections=payload, depth=depth, target="person", config=config, ego=(0., 0., 0.), dt=.1)
    assert tracker.matched_object is boxes[-1]
    assert tracker.person_at_depth(measured_ms - 200, 500, "head_color") is boxes[-3]
    assert tracker.person_at_depth(measured_ms + 501, 500, "head_color") is None
    if with_capture_stamp:
        assert tracker.person_at_depth(measured_ms, 500, "other_camera") is None


def test_unique_original_at_measured_position_resumes_on_first_returning_frame():
    config = policy.Config(reactive_experiment=True)
    state = policy.State(target="person")
    original = dict(person("teal", -.13), bbox_norm=[.32, .12, .55, .76])
    tick = 0

    def step(objects):
        nonlocal tick
        tick += 1
        return policy.step(detections={"objects": objects, "timestamp": tick},
                           depth={"map": np.full((60, 80), 2.4)},
                           odom={"vx": 0., "vy": 0., "wz": 0.}, config=config, state=state, dt=.1)

    for _ in range(2 * config.confirm_hits):
        step([original])
    for _ in range(20):
        step([])
    assert state.tracker.track is None
    assert step([original, dict(original, position=[-.10, 0.])]).values is None
    result = step([original])
    assert state.tracker.track.observed and result.values[0] > 0.


def test_fixed_front_camera_can_search_only_with_its_raw_turn_clearance():
    config = policy.Config(reactive_experiment=True, reactive_intrinsics=(80, 40., 39.5),
                           half_width_m=.20, reactive_rear_m=.46)
    state = policy.State(target="person")

    def step(frame):
        return policy.step(detections={"objects": []}, depth={"map": frame}, odom=None,
                           config=config, state=state, dt=.1)

    clear = np.full((60, 80), 3.)
    assert step(clear).values is None
    state.reactive.last_target_yaw = -.38
    state.last_seen_side = 1.
    result = step(clear)
    assert result.status == policy.SEARCHING and result.values[:5] == [0.] * 5 and result.values[5] < 0.
    blocked = clear.copy()
    blocked[:, 35:45] = .04
    assert step(blocked).values is None


def test_ground_only_steering_columns_do_not_veto_a_clear_checked_search():
    config = policy.Config(reactive_experiment=True, reactive_intrinsics=(80, 40., 39.5),
                           half_width_m=.20, reactive_rear_m=.46)
    state = policy.State(target="person")
    state.reactive.last_target_yaw = -.30
    down = (np.arange(60) - 30.) / 40.
    rows = np.divide(.42, down, out=np.full(60, np.nan), where=down > 0.)
    frame = np.repeat(rows[:, None], 80, axis=1)
    result = policy.step(detections={"objects": []}, depth={"map": frame}, odom=None,
                         config=config, state=state, dt=.1)
    assert result.status == policy.SEARCHING and result.values[:5] == [0.] * 5
