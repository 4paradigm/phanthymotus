import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from plugins.navi import policy, track


def person(hue, position):
    return {"name": "person", "confidence": .92, "position": [position, 0.], "color": hue}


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

    initial = step(0, [], valid)
    assert initial.status == policy.SEARCHING and initial.values[0] == 0. and initial.values[5] != 0.
    for index in range(config.confirm_hits):
        assert step(1 + index, [person("teal", -.05)],
                    {"map": frame, "body_mount_required": True}).values is None
    assert state.tracker.track.observed
    result = step(5, [], valid)
    assert result.status == policy.SEARCHING and result.values[:5] == [0.] * 5
    assert result.values[5] > 0.
    obstacle = frame.copy()
    obstacle[:, 30:50] = .18
    assert step(6, [], {"map": obstacle, "body_from_optical": mount}).values == [0.] * 6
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
    initial = step(clear)
    assert initial.status == policy.SEARCHING and initial.values[0] == 0. and initial.values[5] != 0.
    state.reactive.last_target_yaw = -.38
    state.last_seen_side = 1.
    result = step(clear)
    assert result.status == policy.SEARCHING and result.values[:5] == [0.] * 5 and result.values[5] < 0.
    blocked = clear.copy()
    blocked[:, 35:45] = .04
    assert step(blocked).values == [0.] * 6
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


def test_recovery_pivot_brakes_once_until_new_measured_front_clearance():
    config = policy.Config(reactive_experiment=True, reactive_intrinsics=(80, 40., 39.5),
                           half_width_m=.2, reactive_rear_m=.46, obstacle_stop_m=.60)
    state = policy.State(target="person", last_seen_side=-1.)
    state.reactive.last_target_yaw = .25

    def step(stamp, distance):
        depth = None if distance is None else {"map": np.full((60, 80), distance), "source_ms": stamp}
        return policy.step(detections={"objects": []}, depth=depth, odom={"wz": 0.},
                           config=config, state=state, dt=.1)

    assert step(100, 3.).values[5] > 0.
    assert step(200, .55).values == [0.] * 6
    for stamp, distance in [(200, .55), (250, None), (300, np.nan), (200, 3.), (350, .62)]:
        assert step(stamp, distance).values is None
    assert step(400, .66).values[5] > 0.


@pytest.mark.parametrize("side", [-1, 1])
def test_search_centers_a_consistent_candidate_without_accepting_its_identity(side):
    config = policy.Config(reactive_experiment=True, reactive_intrinsics=(80, 40., 39.5),
                           half_width_m=.20, reactive_rear_m=.46, half_fov_rad=.79)
    state = policy.State(target="person", last_seen_side=-side)
    # The rear has cleared. Ego-motion placed the original on the opposite
    # half of the new view from the side on which it disappeared.
    state.reactive.target_heading = 0.
    state.searching_for_s = .1
    state.tracker.last_measured_point = np.array([2., -side * .40])
    state.reactive.target_hue = "blue"
    candidate = dict(person("yellow", side * .36), bbox_norm=[.44 + side*.18, .2, .56 + side*.18, .8])

    def step(stamp, objects):
        return policy.step(detections={"timestamp": stamp, "objects": objects},
                           depth={"map": np.full((60, 80), 6.)}, odom={"wz": 0.},
                           config=config, state=state, dt=.1)

    for stamp in [.1, .1, .1, .2]:
        assert step(stamp, [candidate]).values[5] * side > 0
    assert step(.3, [candidate, dict(candidate)]).values[5] * side > 0
    for stamp in [.4, .5]:
        assert step(stamp, [candidate]).values[5] * side > 0
    looked = step(.6, [candidate])
    assert looked.values[:5] == [0.] * 5 and looked.values[5] * side < 0
    assert state.tracker.matched_object is None
    # A bridge may republish the same image. It cannot steer indefinitely.
    for _ in range(7):
        expired = step(.6, [candidate])
    assert expired.values[5] * side > 0
    assert step(.7, []).values[5] * side > 0


def test_moving_head_search_uses_the_mount_from_the_person_frame():
    config = policy.Config(reactive_experiment=True, reactive_intrinsics=(80, 40., 39.5),
                           reactive_vertical_intrinsics=(60, 40., 29.5), half_fov_rad=.79)
    mount = np.array([[0., 0., 1., .1], [-1., 0., 0., 0.],
                      [0., -1., 0., .42], [0., 0., 0., 1.]])
    state = policy.State(target="person", last_seen_side=-1.)
    state.tracker.last_measured_point = np.array([2., -.4])
    candidate = dict(person("yellow", .36), bbox_norm=[.62, .2, .74, .8])

    def step(tick, frame, lag_ms):
        ms = 10_000 + tick * 100
        detection = dict(timestamp=ms / 1000., capture_stamp_ns=(ms - lag_ms) * 10**6,
                         capture_frame_id=frame, objects=[candidate])
        depth = dict(map=np.full((60, 80), 6.), body_from_optical=mount, frame_id="front",
                     source_ms=ms, capture_ms=ms, body_mount_required=True)
        return policy.step(detections=detection, depth=depth, odom={"wz": 0.},
                           config=config, state=state, dt=.1)

    for i in range(6):
        result = step(i, "other" if i < 3 else "front", 0 if i < 3 else 100)
        assert result.values[5] > 0
    for i in range(6, 9):
        result = step(i, "front", 0)
    assert result.values[:5] == [0.] * 5 and result.values[5] < 0.


def test_person_reappearing_at_the_end_of_a_sweep_can_guide_a_checked_pivot():
    config = policy.Config(reactive_experiment=True, reactive_intrinsics=(80, 40., 39.5),
                           half_fov_rad=.79)
    state = policy.State(target="person", last_seen_side=-1.)
    state.tracker.last_measured_point = np.array([1., -1.1])
    candidate = dict(person("blue", .65), bbox_norm=[.76, .2, .89, .8])
    for i in range(config.confirm_hits):
        result = policy.step(detections={"timestamp": .1*i, "objects": [candidate]},
                             depth={"map": np.full((60, 80), 6.)}, odom={"wz": 0.},
                             config=config, state=state, dt=.1)
        if i < config.confirm_hits - 1:
            assert result.values is None
    assert result.values is not None and result.values[:5] == [0.] * 5 and result.values[5] < 0.


@pytest.mark.parametrize(("side", "box"), [(1, [.846, .2, 79/80, .8]), (-1, [0., .2, .154, .8])])
def test_post_detour_sweep_does_not_push_a_returning_edge_box_out_of_view(side, box):
    config = policy.Config(reactive_experiment=True, reactive_intrinsics=(80, 40., 39.5),
                           half_fov_rad=.79, floor_wz=.1)
    state = policy.State(target="person", last_seen_side=-side, searching_for_s=.4)
    state.reactive.target_heading = -side * .33
    state.tracker.last_measured_point = np.array([2., -side * .68])
    candidate = dict(person("yellow", side * .84), bbox_norm=box)
    result = policy.step(detections={"timestamp": 1., "objects": [candidate]},
                         depth={"map": np.full((60, 80), 6.)}, odom={"wz": 0.},
                         config=config, state=state, dt=.1)
    assert result.values[:5] == [0.] * 5
    assert result.values[5] == pytest.approx(-side * math.atan2(.68, 2.))
    assert state.tracker.matched_object is None


def test_edge_hint_uses_the_side_of_the_camera_view_with_a_turned_head():
    config = policy.Config(reactive_experiment=True, reactive_intrinsics=(80, 60., 39.5),
                           reactive_vertical_intrinsics=(60, 60., 29.5), half_fov_rad=.6)
    angle = .65
    c, s = math.cos(angle), math.sin(angle)
    mount = np.array([[s, 0., c, 0.], [-c, 0., s, 0.], [0., -1., 0., .42], [0., 0., 0., 1.]])
    state = policy.State(target="person", last_seen_side=1., searching_for_s=.4)
    state.reactive.body_projection = True
    state.reactive.target_heading = .14
    state.tracker.last_measured_point = np.array([2., .28])
    candidate = dict(person("blue", .86), bbox_norm=[.86, .2, 1., .8])
    result = policy.step(detections={"timestamp": 1., "objects": [candidate]},
                         depth={"map": np.full((60, 80), 6.), "body_from_optical": mount},
                         odom={"wz": 0.}, config=config, state=state, dt=.1)
    assert result.values[:5] == [0.] * 5 and result.values[5] < 0.


def test_lone_confirmed_person_reacquires_after_multi_second_occlusion_walk():
    """After >1.2s out of view, a lone person with the already-confirmed hue walking 2m
    down the corridor must reacquire within confirm_hits, instead of staying lost forever.
    """
    cfg = policy.Config(reactive_experiment=True, reactive_intrinsics=(80, 62., 40.),
                        half_fov_rad=0.80, confirm_hits=3, max_coast_s=1.2)
    tracker = track.Tracker()
    depth_near = {"map": np.full((60, 80), 1.0), "source_ms": 1000}

    def det_at(t, u=0.0, dist=1.0, hue="dim vivid green"):
        half_w = 0.15 / dist
        return {
            "timestamp": t,
            "objects": [{
                "name": "person",
                "position": [u, 0.0],
                "bbox_norm": [0.5 + u * 0.5 - half_w, 0.10, 0.5 + u * 0.5 + half_w, 0.90],
                "confidence": 0.91,
                "color": hue,
            }],
        }

    for i in range(4):
        t = 1.0 + i * 0.2
        depth_near["source_ms"] = int(t * 1000)
        tr = tracker.step(detections=det_at(t, dist=1.0), depth=depth_near, target="person", config=cfg,
                          ego=(0.0, 0.0, 0.0), dt=0.2)
    assert tr is not None and tr.observed

    for i in range(20):
        t = 2.0 + i * 0.2
        tracker.step(detections={"timestamp": t, "objects": []}, depth=depth_near, target="person",
                     config=cfg, ego=(0.0, 0.0, 0.0), dt=0.2)
    assert tracker.track is None or not tracker.track.observed

    depth_far = {"map": np.full((60, 80), 3.0), "source_ms": 6000}
    for i in range(cfg.confirm_hits + 1):
        t = 6.2 + i * 0.2
        depth_far["source_ms"] = int(t * 1000)
        tr = tracker.step(detections=det_at(t, u=0.0, dist=3.0), depth=depth_far, target="person", config=cfg,
                          ego=(0.0, 0.0, 0.0), dt=0.2, reacquire_yaw=0.0, reacquire_hue="green")
    assert tr is not None and tr.observed


def test_centered_unique_hue_match_reacquires_past_stale_point_with_neutral_distractor():
    """When search_bearing has centered on a unique hue-matched person alongside a neutral
    distractor after a long occlusion, reacquisition must not be blocked by a stale point.
    """
    cfg = policy.Config(reactive_experiment=True, reactive_intrinsics=(80, 62., 40.))
    tr = track.Tracker()
    tr._confirmed_hues["green"] = 5
    tr.last_measured_point = np.array([2.8, -5.6])
    tr._last_obs_stamp = 100.0
    tr._last_range_source = 100_000
    tr._last_scaled_width = 0.40
    tr.search_hint = track.SearchHint(stamp=118.0, yaw=0.0, width=0.16, border_turn=0.0, frames=3)

    dm = np.full((60, 80), 2.5)
    dets = {
        "timestamp": 118.2,
        "objects": [
            {"name": "person", "confidence": 0.90, "position": [0.02, 0.0],
             "bbox_norm": [0.42, 0.1, 0.58, 0.8], "color": "dim muted green"},
            {"name": "person", "confidence": 0.72, "position": [-0.30, 0.0],
             "bbox_norm": [0.22, 0.1, 0.36, 0.8], "color": "medium gray neutral"},
        ],
    }
    tr.step(detections=dets, depth={"map": dm, "source_ms": 118_200},
            target="person", config=cfg, ego=(0., 0., 0.), dt=0.1,
            reacquire_yaw=0.0, reacquire_hue="green")
    assert tr.track is not None
    assert tr.matched_object["color"] == "dim muted green"


def test_soft_reacquisition_prefers_close_pants_only_foreground_person_over_seated_bystander():
    """After reacquire_grace_s (1.5 s), a close foreground standing person whose
    shirt is clipped above the frame is confirmed instead of staying lost or
    locking onto a farther seated bystander.
    """
    cfg = policy.Config(reactive_experiment=True, reactive_intrinsics=(640, 380., 320.), reacquire_grace_s=1.5)
    tr = track.Tracker()
    tr._confirmed_hues["green"] = 6
    tr.last_measured_point = np.array([1.72, 0.55])
    tr._last_obs_stamp = 100.0
    tr._last_range_source = 100_000
    tr._last_scaled_width = 0.24
    tr._lost_for_s = 2.0

    dm = np.full((360, 640), 3.0)
    dm[75:200, 100:196] = 1.72
    dm[0:360, 210:420] = 0.62

    for i in range(cfg.confirm_hits):
        t = 110.0 + i * 0.25
        dets = {
            "timestamp": t,
            "objects": [
                {"name": "person", "confidence": 0.89, "position": [0.0, 0.0],
                 "bbox_norm": [210 / 640, 0.0, 420 / 640, 1.0], "color": "dark gray neutral"},
                {"name": "person", "confidence": 0.78, "position": [-0.54, 0.0],
                 "bbox_norm": [103 / 640, 78 / 360, 194 / 640, 196 / 360], "color": "bright gray neutral"},
            ],
        }
        tr.step(detections=dets, depth={"map": dm, "source_ms": int(t * 1000)},
                target="person", config=cfg, ego=(0., 0., 0.), dt=0.25,
                reacquire_yaw=0.31, reacquire_hue="green")

    assert tr.track is not None and tr.track.observed
    assert tr.matched_object["color"] == "dark gray neutral"
    assert tr.track.range_m < 1.0


def test_soft_reacquisition_recovers_after_lighting_hue_shift_and_stale_point():
    """Default mode (strict_person_identity=False): recovers cleanly when lighting shifts
    a jacket hue or when last_measured_point is stale.
    """
    cfg = policy.Config(reactive_experiment=True, reactive_intrinsics=(80, 62., 40.), reacquire_grace_s=1.5)
    tr = track.Tracker()
    tr._confirmed_hues["yellow"] = 5
    tr.last_measured_point = np.array([2.8, -5.6])
    tr._last_obs_stamp = 100.0
    tr._last_range_source = 100_000
    tr._lost_for_s = 2.0

    dm = np.full((60, 80), 2.4)
    for i in range(cfg.confirm_hits):
        t = 118.0 + i * 0.25
        dets = {
            "timestamp": t,
            "objects": [
                {"name": "person", "confidence": 0.90, "position": [0.02, 0.0],
                 "bbox_norm": [0.42, 0.1, 0.58, 0.85], "color": "dark muted green"},
            ],
        }
        tr.step(detections=dets, depth={"map": dm, "source_ms": int(t * 1000)},
                target="person", config=cfg, ego=(0., 0., 0.), dt=0.25,
                reacquire_yaw=0.0, reacquire_hue="yellow")

    assert tr.track is not None and tr.track.observed
    assert tr.track.hue == "green"


def test_soft_reacquisition_prefers_moving_human_over_static_humanoid_robot():
    """With equal distance and confidence, a walking human gets the motion bonus over
    a stationary humanoid robot labeled 'person'.
    """
    cfg = policy.Config(reactive_experiment=True, reactive_intrinsics=(80, 62., 40.), reacquire_grace_s=1.5)
    tr = track.Tracker()
    tr._confirmed_hues["blue"] = 5
    tr.last_measured_point = np.array([4.0, -3.0])
    tr._last_obs_stamp = 100.0
    tr._last_range_source = 100_000
    tr._lost_for_s = 2.0

    dm = np.full((60, 80), 2.0)
    tr.step(
        detections={"timestamp": 110.0, "objects": [
            {"name": "person", "confidence": 0.85, "position": [-0.10, 0.0],
             "bbox_norm": [0.38, 0.1, 0.52, 0.85], "color": "medium gray neutral"},
            {"name": "person", "confidence": 0.85, "position": [0.30, 0.0],
             "bbox_norm": [0.58, 0.1, 0.72, 0.85], "color": "dark muted red"},
        ]},
        depth={"map": dm, "source_ms": 110_000}, target="person", config=cfg,
        ego=(0., 0., 0.), dt=0.25, reacquire_yaw=0.0, reacquire_hue="blue",
    )
    for i in range(1, cfg.confirm_hits + 1):
        t = 110.0 + i * 0.25
        pos_x = 0.30 - i * 0.08
        tr.step(
            detections={"timestamp": t, "objects": [
                {"name": "person", "confidence": 0.85, "position": [-0.10, 0.0],
                 "bbox_norm": [0.38, 0.1, 0.52, 0.85], "color": "medium gray neutral"},
                {"name": "person", "confidence": 0.85, "position": [pos_x, 0.0],
                 "bbox_norm": [0.45 + pos_x * 0.5, 0.1, 0.59 + pos_x * 0.5, 0.85], "color": "dark muted red"},
            ]},
            depth={"map": dm, "source_ms": int(t * 1000)}, target="person", config=cfg,
            ego=(0., 0., 0.), dt=0.25, reacquire_yaw=0.0, reacquire_hue="blue",
        )
    assert tr.track is not None and tr.track.observed
    assert tr.matched_object["color"] == "dark muted red"


def test_soft_reacquisition_waits_for_detour_and_turn_back_before_taking_over_bystander():
    """While actively detouring around a box (avoid.edge set) or turning back toward the
    original person (|target_heading| > return_tolerance), soft reacquisition must NOT hijack
    onto a seated bystander visible on the detour side. Once the detour clears and turn-back
    finishes, soft reacquisition may proceed after reacquire_grace_s.
    """
    cfg = policy.Config(
        reactive_experiment=True, reactive_rear_m=0.46, half_width_m=0.20,
        stop_distance_m=0.60, obstacle_stop_m=0.60, floor_wz=0.25, vx_max=0.30,
        reactive_intrinsics=(80, 62., 40.),
        reacquire_grace_s=1.5,
    )
    state = policy.State(target="person")
    dm = np.full((60, 80), 2.5)

    for i in range(4):
        t = 1.0 + i * 0.2
        policy.step(
            detections={"timestamp": t, "objects": [
                {"name": "person", "confidence": 0.92, "position": [0.0, 0.0],
                 "bbox_norm": [0.40, 0.10, 0.60, 0.85], "color": "dim muted green"},
            ]},
            depth={"map": dm, "source_ms": int(t * 1000)},
            odom={"vx": 0., "vy": 0., "wz": 0.}, config=cfg, state=state, dt=0.2,
        )
    assert state.tracker.track is not None and state.tracker.track.observed

    state.tracker.track = None
    state.tracker.last_measured_point = None
    state.reactive.side = 1
    state.reactive.commit_side = 1
    state.reactive.remaining = 1.0
    state.reactive.target_heading = -0.9
    state.reactive.last_target_yaw = -0.9
    state.reactive.target_hue = "green"

    bystander = {"name": "person", "confidence": 0.72, "position": [-0.25, 0.0],
                 "bbox_norm": [0.30, 0.30, 0.44, 0.55], "color": "bright gray neutral"}
    for i in range(15):
        t = 3.0 + i * 0.2
        policy.step(
            detections={"timestamp": t, "objects": [bystander]},
            depth={"map": dm, "source_ms": int(t * 1000)},
            odom={"vx": 0.15, "vy": 0., "wz": 0.15}, config=cfg, state=state, dt=0.2,
        )
    assert state.tracker.track is None, "Must not lock onto bystander during active detour"

    state.reactive.commit_side = 0
    state.reactive.side = 0
    state.reactive.remaining = 0.0
    state.reactive.target_heading = -0.8
    for i in range(10):
        t = 7.0 + i * 0.2
        policy.step(
            detections={"timestamp": t, "objects": [bystander]},
            depth={"map": dm, "source_ms": int(t * 1000)},
            odom={"vx": 0., "vy": 0., "wz": 0.}, config=cfg, state=state, dt=0.2,
        )
    assert state.tracker.track is None, "Must not lock onto bystander before turn-back completes"

    state.tracker.last_measured_point = np.array([2.0, 0.0])
    state.reactive.target_heading = 0.0
    for i in range(12):
        t = 10.0 + i * 0.2
        policy.step(
            detections={"timestamp": t, "objects": [bystander]},
            depth={"map": dm, "source_ms": int(t * 1000)},
            odom={"vx": 0., "vy": 0., "wz": 0.}, config=cfg, state=state, dt=0.2,
        )
    assert state.tracker.track is not None and state.tracker.track.observed


def test_initial_person_selection_prefers_centered_target_over_edge_bystander():
    """When starting a track with multiple visible people, prefer the centered person
    directly ahead over a slightly higher-confidence bystander at the image edge.
    """
    cfg = policy.Config(reactive_experiment=True, reactive_intrinsics=(80, 62., 40.), half_fov_rad=0.80)
    tr = track.Tracker()
    dm = np.full((60, 80), 2.5)
    dets = {
        "timestamp": 1.0,
        "objects": [
            {"name": "person", "confidence": 0.93, "position": [0.75, 0.0],
             "bbox_norm": [0.80, 0.10, 0.98, 0.90], "color": "medium muted green"},
            {"name": "person", "confidence": 0.78, "position": [-0.02, 0.0],
             "bbox_norm": [0.44, 0.15, 0.54, 0.85], "color": "dim muted yellow"},
        ],
    }
    tr.step(detections=dets, depth={"map": dm, "source_ms": 1000},
            target="person", config=cfg, ego=(0., 0., 0.), dt=0.2)
    assert tr.matched_object is not None
    assert tr.matched_object["color"] == "dim muted yellow"


def test_post_detour_turn_back_turns_toward_right_edge_hue_matched_person():
    """During post-detour turn-back, if odometry drift flipped target_heading positive
    (left) while the hue-matched original person reappears on the right edge, pivot
    right toward the person instead of turning left and losing them.
    """
    cfg = policy.Config(
        reactive_experiment=True, reactive_rear_m=0.46, half_width_m=0.20,
        stop_distance_m=0.60, obstacle_stop_m=0.60, floor_wz=0.25,
        reactive_intrinsics=(80, 62., 40.), half_fov_rad=0.80,
    )
    state = policy.State(target="person")
    state.tracker._confirmed_hues["green"] = 6
    state.tracker.last_measured_point = np.array([2.0, -0.5])
    state.reactive.edge = None
    state.reactive.side = 0
    state.reactive.target_heading = 0.45  # drifted positive (left)
    state.reactive.target_hue = "green"

    dm = np.full((60, 80), 2.5)
    dets = {
        "timestamp": 5.0,
        "objects": [
            {"name": "person", "confidence": 0.92, "position": [0.90, 0.0],
             "bbox_norm": [0.86, 0.10, 0.99, 0.90], "color": "medium muted green"},
        ],
    }
    decision = policy.step(
        detections=dets, depth={"map": dm, "source_ms": 5000},
        odom={"vx": 0., "vy": 0., "wz": 0.}, config=cfg, state=state, dt=0.1,
    )
    assert decision.values is not None
    assert decision.values[0] == 0.0
    assert decision.values[5] < -0.20  # must turn RIGHT toward the right-edge person


def test_lost_target_continues_sweeping_past_single_half_fov_when_turn_clear():
    """After losing a target on a narrow-FOV camera, if 1 * half_fov_rad beyond
    last_target_yaw finds nobody and turn_clear holds, continue rotating via _search
    instead of stalling in '等待目标' until idle_timeout_s.
    """
    cfg = policy.Config(
        reactive_experiment=True, reactive_rear_m=0.46, half_width_m=0.20,
        stop_distance_m=0.60, obstacle_stop_m=0.60, floor_wz=0.25,
        reactive_intrinsics=(80, 62., 40.), half_fov_rad=0.576,
    )
    state = policy.State(target="person", last_seen_side=1.0)
    # Already swept past 1 * half_fov_rad (last_target_yaw = +0.60 while last_seen_side = +1)
    state.reactive.last_target_yaw = 0.60
    dm = np.full((60, 80), 3.0)
    decision = policy.step(
        detections={"timestamp": 5.0, "objects": []},
        depth={"map": dm, "source_ms": 5000},
        odom={"vx": 0., "vy": 0., "wz": 0.}, config=cfg, state=state, dt=0.1,
    )
    assert decision.status == policy.SEARCHING
    assert decision.values is not None and abs(decision.values[5]) >= cfg.floor_wz


def test_soft_reacquire_stays_enabled_during_post_detour_search_centering():
    """Once post-detour recovery search has started (searching_for_s > 0), soft
    reacquisition remains allowed even if pivoting to center a person shifts
    avoid.target_heading away from zero.
    """
    cfg = policy.Config(
        reactive_experiment=True, reactive_rear_m=0.46, half_width_m=0.20,
        stop_distance_m=0.60, obstacle_stop_m=0.60, floor_wz=0.25,
        reactive_intrinsics=(80, 62., 40.),
        reacquire_grace_s=1.0,
    )
    state = policy.State(target="person", searching_for_s=0.5)
    state.tracker._confirmed_hues["blue"] = 5
    state.tracker.last_measured_point = np.array([2.0, 1.0])
    state.tracker._lost_for_s = 1.5
    state.reactive.edge = None
    state.reactive.target_heading = 0.46  # shifted during centering pivot
    dm = np.full((60, 80), 2.2)
    centered = {"name": "person", "confidence": 0.90, "position": [0.0, 0.0],
                "bbox_norm": [0.40, 0.10, 0.60, 0.85], "color": "dark gray neutral"}
    for i in range(cfg.confirm_hits):
        t = 10.0 + i * 0.2
        policy.step(
            detections={"timestamp": t, "objects": [centered]},
            depth={"map": dm, "source_ms": int(t * 1000)},
            odom={"vx": 0., "vy": 0., "wz": 0.}, config=cfg, state=state, dt=0.2,
        )
    assert state.tracker.track is not None and state.tracker.track.observed


def test_default_reacquisition_ignores_clothing_hue_shift():
    """In default mode (strict_person_identity=False), reacquisition does not
    require matching the previous clothing hue, so a returning person at the
    expected position is reacquired immediately even if lighting shifted hue.
    """
    config = policy.Config(reactive_experiment=True)
    state = policy.State(target="person")
    objects = ([[person("green", -.23)]] * config.confirm_hits + [[]] * 20
               + [[person("yellow", -.23)]] * config.confirm_hits)
    for index, frame in enumerate(objects):
        policy.step(detections={"objects": frame, "timestamp": index},
                    depth={"map": np.full((60, 80), 2.4)}, odom={"vx": 0., "vy": 0., "wz": 0.},
                    config=config, state=state, dt=.1)
    assert state.tracker.track is not None and state.tracker.track.observed


def test_lost_for_s_advances_on_reused_vop_stamps():
    """At 10 Hz policy / 3.3 Hz VOP, _lost_for_s must advance on wall-clock dt
    (even when VOP timestamps repeat) so reacquire_grace_s=1.5s takes ~1.5s,
    not ~4.5s.
    """
    cfg = policy.Config(reactive_experiment=True, reactive_intrinsics=(80, 62., 40.), reacquire_grace_s=1.5)
    tr = track.Tracker()
    tr.last_measured_point = np.array([2.5, 0.0])
    dm = np.full((60, 80), 2.5)
    for tick in range(16):
        # VOP updates only every 3rd policy tick (~3.3 Hz)
        vop_ts = 10.0 + (tick // 3) * 0.3
        tr.step(
            detections={"timestamp": vop_ts, "objects": []},
            depth={"map": dm, "source_ms": int(vop_ts * 1000)},
            target="person", config=cfg, ego=(0., 0., 0.6), dt=0.1,
            reacquire_yaw=0.0, allow_soft_reacquire=True,
        )
    assert tr._lost_for_s >= cfg.reacquire_grace_s


def test_wide_search_pauses_rotation_for_tentative_person_confirmation():
    """During wide reacquire sweep, once a tentative person track starts
    confirming, search must pause spinning instead of sweeping them out of FOV.
    """
    cfg = policy.Config(
        reactive_experiment=True, reactive_intrinsics=(80, 40., 39.5),
        half_fov_rad=0.79, search_rate=0.6, reacquire_grace_s=0.0,
    )
    state = policy.State(target="person", last_seen_side=1., searching_for_s=1.0)
    state.tracker.last_measured_point = np.array([0.2, 1.0])
    state.tracker._lost_for_s = 2.0
    state.reactive.last_target_yaw = 1.37
    state.commanded = (0., 0., -0.6)

    cand = dict(person("red", 0.10), bbox_norm=[0.45, 0.15, 0.65, 0.85])
    dm = np.full((60, 80), 2.0)
    decision = policy.step(
        detections={"timestamp": 20.0, "objects": [cand]},
        depth={"map": dm, "source_ms": 20_000},
        odom={"vx": 0., "vy": 0., "wz": 0.6}, config=cfg, state=state, dt=0.1,
    )
    assert state.tracker.track is not None and state.tracker.track.state == track.TENTATIVE
    assert decision.status == policy.SEARCHING
    assert decision.values is None or decision.values[5] == 0.0


def test_soft_fallback_preserves_two_hit_tentative_track_with_multiple_people():
    """With 2 visible people after reacquire_grace_s, an existing TENTATIVE
    track at hits=2 must confirm on hit 3 via _associate() instead of being
    replaced and wiped when the other person scores slightly higher.
    """
    cfg = policy.Config(reactive_experiment=True, reactive_intrinsics=(80, 62., 40.), reacquire_grace_s=1.5)
    tr = track.Tracker()
    tr.last_measured_point = np.array([4.0, -3.0])
    tr._lost_for_s = 2.0
    dm = np.full((60, 80), 2.2)

    p1 = {"name": "person", "confidence": 0.90, "position": [0.05, 0.0],
          "bbox_norm": [0.45, 0.1, 0.60, 0.85], "color": "dark blue"}
    p2 = {"name": "person", "confidence": 0.85, "position": [-0.35, 0.0],
          "bbox_norm": [0.25, 0.1, 0.40, 0.85], "color": "dark red"}

    for i in range(2):
        t = 100.0 + i * 0.25
        tr.step(
            detections={"timestamp": t, "objects": [p1, p2]},
            depth={"map": dm, "source_ms": int(t * 1000)}, target="person", config=cfg,
            ego=(0., 0., 0.), dt=0.25, reacquire_yaw=0.0, allow_soft_reacquire=True,
        )
    assert tr.track is not None and tr.track.state == track.TENTATIVE and tr.track.hits == 2

    # On hit 3, p2 jumps in confidence so _select_soft_candidate would pick p2,
    # yet p1 is still cleanly visible and should confirm the existing hits=2 track.
    p2_higher = dict(p2, confidence=0.99, position=[0.0, 0.0], bbox_norm=[0.42, 0.1, 0.58, 0.85])
    tr.step(
        detections={"timestamp": 100.5, "objects": [p1, p2_higher]},
        depth={"map": dm, "source_ms": 100_500}, target="person", config=cfg,
        ego=(0., 0., 0.), dt=0.25, reacquire_yaw=0.0, allow_soft_reacquire=True,
    )
    assert tr.track is not None and tr.track.observed


def test_reacquire_search_pauses_on_two_hit_tentative_during_return_probe():
    """During return probe ('近场清晰，朝最近目标方位复探'), once a tentative
    track reaches hits=2, search pauses spinning so hit 3 can confirm.
    """
    cfg = policy.Config(
        reactive_experiment=True, reactive_intrinsics=(80, 40., 39.5),
        half_fov_rad=0.79, search_rate=0.6, reacquire_grace_s=0.0,
    )
    state = policy.State(target="person", last_seen_side=-1., searching_for_s=1.0)
    state.tracker.last_measured_point = np.array([-1.0, 0.2])
    state.tracker._lost_for_s = 2.0
    state.reactive.last_target_yaw = 2.94
    state.commanded = (0., 0., 0.6)

    cand = dict(person("red", 0.05), bbox_norm=[0.42, 0.15, 0.62, 0.85])
    dm = np.full((60, 80), 2.0)
    for i in range(2):
        decision = policy.step(
            detections={"timestamp": 30.0 + 0.2 * i, "objects": [cand]},
            depth={"map": dm, "source_ms": 30_000 + 200 * i},
            odom={"vx": 0., "vy": 0., "wz": 0.6}, config=cfg, state=state, dt=0.1,
        )
    assert state.tracker.track is not None and state.tracker.track.state == track.TENTATIVE
    assert state.tracker.track.hits == 2
    assert decision.status == policy.SEARCHING
    assert decision.values is None or decision.values[5] == 0.0


def test_prolonged_detour_loss_allows_soft_reacquire_of_lone_centered_person():
    """After prolonged target loss during post-detour turn-back ('回正并重捕目标'),
    a lone centered high-confidence person in view must be reacquired instead of
    staying lost indefinitely while target_heading > return_tolerance.
    """
    cfg = policy.Config(
        reactive_experiment=True, reactive_rear_m=0.46, half_width_m=0.20,
        stop_distance_m=0.60, obstacle_stop_m=0.60, floor_wz=0.25,
        reactive_intrinsics=(80, 62., 40.), reacquire_grace_s=1.5,
    )
    state = policy.State(target="person")
    state.tracker.last_measured_point = np.array([2.0, -2.0])
    state.reactive.edge = None
    state.reactive.target_heading = -0.8
    state.reactive.detour_lost_s = 2.6

    centered = {"name": "person", "confidence": 0.94, "position": [0.05, 0.0],
                "bbox_norm": [0.40, 0.10, 0.60, 0.85], "color": "dark blue"}
    dm = np.full((60, 80), 2.2)
    for i in range(18):
        t = 50.0 + i * 0.2
        policy.step(
            detections={"timestamp": t, "objects": [centered]},
            depth={"map": dm, "source_ms": int(t * 1000)},
            odom={"vx": 0., "vy": 0., "wz": 0.}, config=cfg, state=state, dt=0.2,
        )
        if state.tracker.track is not None and state.tracker.track.observed:
            break
    assert state.tracker.track is not None and state.tracker.track.observed
