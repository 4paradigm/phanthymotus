import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from plugins.navi import policy


def person(hue, position=0.):
    mid = (1. + position) / 2.
    return {"name": "person", "color": hue, "confidence": .88,
            "position": [position, 0.], "bbox_norm": [mid - .04, .25, mid + .04, .75]}


@pytest.mark.parametrize("early_crossing", [False, True])
def test_reacquire_hue_established_before_the_first_depth_arrives(early_crossing):
    config = policy.Config(reactive_experiment=True, reactive_intrinsics=(80, 40., 39.5),
                           strict_person_identity=True)
    state = policy.State(target="person")
    tick = 0

    def step(people, distance):
        nonlocal tick
        tick += 1
        return policy.step(detections={"objects": people, "timestamp": tick * .1},
                           depth={"map": np.full((60, 80), distance)} if distance else None,
                           odom={"wz": 0.}, config=config, state=state, dt=.1)

    for i in range(config.confirm_hits):
        others = [person("teal", .1)] if early_crossing and i == 1 else []
        step([person("lime"), *others], None)
    assert state.tracker.track.observed and not state.tracker.track.range_known
    for _ in range(config.confirm_hits + 1):
        step([person("yellow")], 3.)
    for _ in range(20):
        step([], 3.)
    assert state.tracker.track is None
    for people in ([person("green")], [person("yellow", -.1), person("yellow", .1)]):
        for _ in range(config.confirm_hits):
            step(people, 3.)
        assert state.tracker.track is None
    for _ in range(config.confirm_hits):
        decision = step([person("lime")], 3.)
    if early_crossing:
        assert state.tracker.track is None
    else:
        assert state.tracker.track and state.tracker.track.observed
        assert decision.values[0] > 0.


@pytest.mark.parametrize("side", [-1., 1.])
@pytest.mark.parametrize("continuous", [False, True])
def test_search_centers_small_offsets_only_for_a_continuously_visible_person(side, continuous):
    config = policy.Config(reactive_experiment=True, reactive_intrinsics=(80, 40., 39.5),
                           strict_person_identity=True,
                           half_width_m=.20, reactive_rear_m=.46, half_fov_rad=.79, floor_wz=.30)
    state = policy.State(target="person", last_seen_side=1.)

    def step(i, objects, distance):
        return policy.step(detections={"objects": objects, "timestamp": i * .2},
                           depth={"map": np.full((60, 80), distance), "source_ms": i * 200},
                           odom={"wz": 0.}, config=config, state=state, dt=.2)

    for i in range(5):
        step(i, [person("yellow")], 2.)
    # A continuous view with contrary depth can hold the person's bearing.
    # After an occlusion the original direction still warrants a checked pivot.
    for i in range(5, 25):
        step(i, [person("yellow")] if continuous else [], 6.)
    assert state.tracker.track is None
    for i, offset in enumerate((.10, .08, .08, -.08, .08, -.08, .08), start=25):
        decision = step(i, [person("yellow", side * offset)], 6.)
        if i < 27:
            continue
        if continuous:
            assert not any(decision.values or [])
        else:
            assert decision.values[:5] == [0.] * 5
            assert -side * offset * decision.values[5] > 0.
            assert abs(decision.values[5]) >= config.floor_wz
    for i in range(32, 35):
        decision = step(i, [person("yellow", side * .40)], 6.)
    assert decision.values[:5] == [0.] * 5
    assert -side * decision.values[5] >= config.floor_wz


@pytest.mark.parametrize("interruption", [None, "two people", "named target crossing", "unfamiliar hue", "wrong size", "repeated capture", "reused depth"])
def test_walking_person_can_leave_the_old_range_if_the_same_box_stayed_in_view(interruption):
    config = policy.Config(reactive_experiment=True, reactive_intrinsics=(80, 40., 39.5),
                           strict_person_identity=True)
    state = policy.State(target="person#lime" if interruption == "named target crossing" else "person")
    now = 0.

    def step(distance, depth_range, extra=(), hue="lime", capture=None):
        nonlocal now
        now += .2
        obj = person(hue)
        # A fixed-size person walks away. Several old depth frames show the
        # background at the current box while the original remains in view.
        width = .24 / distance
        obj["bbox_norm"] = [.5 - width / 2., .25, .5 + width / 2., .75]
        return policy.step(detections={"timestamp": now, "objects": [obj, *extra],
                                       "capture_stamp_ns": int((now if capture is None else capture) * 1e9)},
                           depth={"map": np.full((60, 80), depth_range),
                                  "source_ms": 1000 if interruption == "reused depth" else round(now * 1000)},
                           odom={"vx": 0., "wz": 0.}, config=config, state=state, dt=.2)

    for _ in range(config.confirm_hits + 2):
        step(2., 2.)
    frozen_capture = now + 7 * .2
    for i in range(17):
        extra = [person("lime", .05)] if interruption == "two people" and i == 7 else []
        if interruption == "named target crossing" and i == 7:
            extra = [person("green", .05)]
        hue = "green" if interruption == "unfamiliar hue" and i == 7 else "lime"
        capture = frozen_capture if interruption == "repeated capture" and 7 <= i <= 12 else None
        step(2. + i * .1, 8., extra, hue, capture)
    assert state.tracker.track is None
    for _ in range(config.confirm_hits):
        result = step(2.6 if interruption == "wrong size" else 3.7, 3.7)
    if interruption:
        assert state.tracker.track is None
    else:
        assert state.tracker.track and state.tracker.track.observed
        assert result.values[0] > 0.


@pytest.mark.parametrize("other_offset", [.72, .04])
@pytest.mark.parametrize("fresh_ranges", [True, False])
def test_visible_original_walks_past_another_person(other_offset, fresh_ranges):
    cfg = policy.Config(reactive_experiment=True, reactive_intrinsics=(80, 40., 39.5), strict_person_identity=True)
    state = policy.State(target="person")
    stamp = 0

    def step(distance, depth_range, *, other=False, source=None):
        nonlocal stamp
        stamp += 200
        original = person("lime")
        width = .24 / distance
        original["bbox_norm"][0:3:2] = [.5 - width / 2., .5 + width / 2.]
        people = [original, person("lime", other_offset)] if other else [original]
        policy.step(detections={"objects": people, "timestamp": stamp / 1000.},
                    depth={"map": np.full((60, 80), depth_range), "source_ms": source or stamp},
                    odom={"wz": 0.}, config=cfg, state=state, dt=.2)
        return original

    for _ in range(cfg.confirm_hits + 2):
        step(2., 2.)
    for i in range(17):
        step(2. + i * .1, 8., other=True)
    assert state.tracker.track is None
    first_depth = stamp + 200
    for _ in range(cfg.confirm_hits + 1):
        original = step(3.7, 3.7, other=True, source=None if fresh_ranges else first_depth)
    if other_offset == .72 and fresh_ranges:
        assert state.tracker.track and state.tracker.track.observed
        assert state.tracker.matched_object is original
    else:
        assert state.tracker.track is None or not state.tracker.track.observed
