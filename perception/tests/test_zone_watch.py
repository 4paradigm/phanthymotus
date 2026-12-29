"""Zone occupancy uses injected monotonic times; no camera, model or ROS runtime."""

import json
import threading
from types import SimpleNamespace

import pytest

from plugins import zone_watch
from plugins.zone_watch import ZoneTracker, ZoneWatchPlugin
from vision_stubs import _FakeExecutor, _FakeNode


PERSON = {"name": " Person ", "position": [0, 0.1], "confidence": 0.86}
HIT = {"timestamp": 1000, "count": 1, "objects": [PERSON]}
MISS = {"timestamp": 1001, "count": 0, "objects": []}
TOPIC = "/head/objects"


def test_single_frame_cannot_wake_and_a_gap_cannot_complete_dwell():
    tracker = ZoneTracker(dwell_s=0.2, release_s=1)
    assert tracker.update({"objects": [PERSON] * 3}, 0) is None
    assert tracker.tick(0.5) is None
    assert tracker.state == "candidate"
    assert tracker.tick(1.1) is None
    assert tracker.state == "idle"
    assert tracker.update(HIT, 2) is None
    assert tracker.update(HIT, 3.1) is None  # resumed before the timer ran
    assert tracker.dwell_count == 0


def test_dwell_uses_elapsed_time_and_best_current_match_once(monkeypatch):
    roi = [0.24, 0.33, 0.76, 0.79]
    tracker = ZoneTracker(zone_name="entry", roi=roi, labels=[" PERSON", "bag"])
    monkeypatch.setattr(zone_watch, "time", SimpleNamespace(time=lambda: 1797320000.0))
    for now in (0, 0.001, 0.02, 1, 2, 2.999):
        assert tracker.update(HIT, now) is None
    frame = {"objects": [{**PERSON, "name": "bag", "confidence": 0.3}, PERSON,
                         {**PERSON, "confidence": 0.99, "position": [-1, 1]}]}
    assert tracker.update(frame, 3.1) == {
        "event": "zone_dwell", "priority": 1, "log_type": True, "zone": "entry",
        "label": "person", "count": 2, "dwell_s": 3.1, "confidence": 0.86,
        "position_norm": [0.5, 0.55], "timestamp": 1797320000.0,
    }
    for now in range(4, 20):
        assert tracker.update(HIT, now) is None
    assert tracker.dwell_count == 1


def test_short_misses_preserve_candidate_and_active_then_depart_once():
    tracker = ZoneTracker(dwell_s=1, release_s=1.5)
    assert tracker.update(HIT, 0) is None
    assert tracker.update(MISS, 0.5) is None
    assert tracker.update(HIT, 1)["dwell_s"] == 1
    assert tracker.update(MISS, 1.5) is None
    assert tracker.update(HIT, 2) is None
    assert tracker.update(MISS, 3.49) is None
    cleared = tracker.update(MISS, 3.5)
    assert cleared.pop("timestamp") > 0
    assert cleared == {"event": "zone_cleared", "priority": 0, "log_type": True,
                       "zone": "zone", "held_s": 2, "reason": "departed"}
    assert tracker.state == "idle"
    assert tracker.update(MISS, 4) is None
    assert tracker.tick(6) is None


def test_cooldown_starts_at_dwell_and_survives_departure():
    tracker = ZoneTracker(dwell_s=0.5, release_s=1, cooldown_s=3)
    tracker.update(HIT, 0)
    assert tracker.update(HIT, 0.5)["event"] == "zone_dwell"
    assert tracker.update(MISS, 1.5)["reason"] == "departed"
    for now in (1.6, 2.1, 3, 3.499):
        assert tracker.update(HIT, now) is None
    assert tracker.update(HIT, 3.5)["event"] == "zone_dwell"


def test_missing_candidate_resets_and_timeout_only_clears_once():
    tracker = ZoneTracker(dwell_s=0.5, release_s=1, wake_priority=0)
    tracker.update(HIT, 0)
    assert tracker.update(MISS, 1) is None
    assert tracker.state == "idle"
    assert tracker.update(HIT, 1.1) is None
    assert tracker.update(HIT, 1.6)["priority"] == 0
    assert tracker.update({"objects": "invalid"}, 2.1) is None
    assert tracker.tick(2.5) is None
    event = tracker.tick(2.7)
    assert (event["event"], event["reason"], event["priority"]) == (
        "zone_cleared", "input_timeout", 0)
    assert tracker.tick(4) is None
    assert tracker.dwell_count == 1  # Counted even when priority 0 wakes nobody.


def test_bbox_uses_target_area_only_with_a_valid_image_size():
    # 6 of 40 horizontal pixels in the zone; the centre is to its left.
    obj = {**PERSON, "position": [-0.14, -0.2], "bbox": [66, 30, 106, 50]}
    frame = {"objects": [obj], "image_size": [200, 100]}
    tracker = ZoneTracker(roi=[0.5, 0.25, 0.9, 0.75], dwell_s=0.5)
    tracker.update({"objects": [obj]}, 0)
    tracker.update({**frame, "image_size": [0, 100]}, 0.5)
    assert tracker.hit_count == 0
    tracker.update(frame, 1)
    assert tracker.update(frame, 1.5)["position_norm"] == [0.43, 0.4]
    # A centre inside is not an alternative when the valid box fails overlap.
    tracker = ZoneTracker(roi=[0.4, 0.4, 0.6, 0.6])
    tracker.update({**frame, "objects": [{**PERSON, "bbox": [0, 0, 200, 100]}]}, 0)
    assert tracker.hit_count == 0
    tracker.update({**frame, "objects": [{**PERSON, "bbox": [0, 0, 0, 0]}]}, 1)
    assert tracker.hit_count == 1


def _person(box, size=(1000, 1000)):
    return {"objects": [{**PERSON, "bbox": list(box)}], "image_size": list(size)}


def test_bottom_anchor_uses_the_foot_point_not_the_box():
    # Door threshold at y=0.6: a person seen through the glass stands above it.
    tracker = ZoneTracker(roi=[0.3, 0.6, 0.7, 1.0], anchor="bottom", dwell_s=0.5)
    outside = _person((450, 300, 520, 560))
    for now in (0, 0.5, 1):
        assert tracker.update(outside, now) is None
    assert tracker.hit_count == 0
    inside = _person((450, 300, 560, 700))
    tracker.update(inside, 2)
    event = tracker.update(inside, 2.5)
    assert event["position_norm"] == [0.505, 0.7]
    assert event["height_norm"] == 0.4
    # Without a pixel box and image size there is no foot point to check.
    tracker = ZoneTracker(roi=[0, 0, 1, 1], anchor="bottom")
    tracker.update(HIT, 0)
    tracker.update({**inside, "image_size": None}, 1)
    assert tracker.hit_count == 0


def test_min_height_drops_far_targets():
    tracker = ZoneTracker(anchor="bottom", min_height=0.3, dwell_s=0.5)
    tracker.update(_person((0, 0, 100, 290)), 0)
    assert tracker.hit_count == 0
    tracker.update(_person((0, 0, 100, 300)), 1)
    assert tracker.hit_count == 1


def test_approach_wakes_only_for_a_growing_box():
    leaving = ZoneTracker(anchor="bottom", approach=0.15, dwell_s=0.5)
    for i, now in enumerate((0, 0.5, 1, 1.5, 2)):
        assert leaving.update(_person((400, 300, 480, 700 - 20 * i)), now) is None
    standing = ZoneTracker(anchor="bottom", approach=0.15, dwell_s=0.5)
    for now in (0, 0.5, 1, 1.5, 2):
        assert standing.update(_person((400, 300, 480, 600)), now) is None
    assert leaving.dwell_count == standing.dwell_count == 0

    entering = ZoneTracker(anchor="bottom", approach=0.15, dwell_s=0.5)
    assert entering.update(_person((400, 300, 480, 500)), 0) is None
    assert entering.update(_person((400, 300, 480, 520)), 0.5) is None  # +10%: dwell met, not growth
    event = entering.update(_person((400, 300, 480, 540)), 1)
    assert (event["event"], event["growth"], event["dwell_s"]) == ("zone_dwell", 0.2, 1)


def test_approach_is_measured_from_far_away_before_min_height():
    tracker = ZoneTracker(anchor="bottom", min_height=0.3, approach=0.3, dwell_s=0.2)
    for i, height in enumerate((200, 210, 240, 290)):
        assert tracker.update(_person((500, 300, 560, 300 + height)), i * 0.5) is None
    assert tracker.hit_count == 0  # Followed while far, but not yet a hit.
    tracker.update(_person((500, 300, 580, 640)), 2)
    event = tracker.update(_person((520, 300, 620, 700)), 2.5)
    assert (event["height_norm"], event["growth"]) == (0.4, 1.0)


@pytest.mark.parametrize("second", [
    (800, 300, 880, 520),  # elsewhere in the picture
    (110, 200, 400, 800),  # same place, far too large to be the same target
])
def test_growth_never_spans_two_targets(second):
    # A person walks off while another, larger one shows up: nobody approached.
    tracker = ZoneTracker(anchor="bottom", approach=0.15, dwell_s=0.2)
    tracker.update(_person((100, 300, 160, 450)), 0)
    for now in (0.5, 1, 1.5):
        assert tracker.update(_person(second), now) is None
    assert tracker.dwell_count == 0


def test_camera_pan_does_not_look_like_approach():
    tracker = ZoneTracker(anchor="bottom", approach=0.15, dwell_s=0.2)
    for i, x in enumerate((100, 200, 150, 250, 100)):
        y = 300 + x // 2
        assert tracker.update(_person((x, y, x + 100, y + 280)), i * 0.5) is None


def _crowd(*people):
    """One frame of people given as (centre x, height[, share of the height in view])."""
    boxes = [[x - 40, 1000 - h, x + 40, 1000 - h + h * (shown[0] if shown else 1)]
             for x, h, *shown in people]
    return {"objects": [{**PERSON, "bbox": box} for box in boxes], "image_size": [1000, 1000]}


def _walk(tracker, frames, start=0.0):
    """Feed frames 0.5 s apart; return the time and position of each dwell event."""
    events = [(start + i * 0.5, tracker.update(_crowd(*people), start + i * 0.5))
              for i, people in enumerate(frames)]
    return [(now, e["position_norm"][0]) for now, e in events if e and e["event"] == "zone_dwell"]


def _approach_tracker(**settings):
    return ZoneTracker(**{"anchor": "bottom", "min_height": 0.35, "approach": 0.4,
                          "dwell_s": 0.4, "release_s": 2, "cooldown_s": 5, **settings})


STAYS = (700, 600)  # Already greeted, still standing at the desk.
COMING = [(200, h) for h in (300, 360, 430, 500, 600)]


def test_newcomer_fires_while_someone_else_is_still_standing_there():
    tracker = _approach_tracker()
    assert _walk(tracker, [[(700, h)] for h in (300, 400, 500, 600)]) == [(1.0, 0.7)]
    assert _walk(tracker, [[STAYS]] * 12, 2) == []  # Standing on is no reason to fire again.
    assert _walk(tracker, [[STAYS, p] for p in COMING], 8) == [(9.0, 0.2)]
    assert tracker.last_event["returning"] is False
    assert tracker.last_event["count"] == 2 and tracker.last_event["dwell_s"] == 0.5
    assert _walk(tracker, [[STAYS, COMING[-1]]] * 20, 10.5) == []
    assert tracker.dwell_count == 2


def test_people_arriving_together_share_one_event():
    tracker = _approach_tracker()
    together = [[(700, h), (200, h - 80)] for h in (300, 400, 500, 600, 700)]
    assert len(_walk(tracker, together)) == 1
    # The slower one got close during the cooldown: not fired late, long after it stopped.
    assert _walk(tracker, [together[-1]] * 20, 2.5) == []


def test_same_target_fires_again_only_after_leaving_the_zone():
    tracker = _approach_tracker(cooldown_s=0)
    assert len(_walk(tracker, [[STAYS, p] for p in COMING])) == 1
    pacing = [[STAYS, (200, h)] for h in (500, 420, 500, 600, 500, 600)]
    assert _walk(tracker, pacing, 2.5) == []
    away = [[STAYS, (200, h)] for h in (500, 400, 300, 300, 300, 300, 300)]
    assert _walk(tracker, away, 5.5) == []
    assert len(_walk(tracker, [[STAYS, p] for p in COMING], 9)) == 1


@pytest.mark.parametrize("frames", [
    # Walks past behind the standing person: covered and cut short, then whole again.
    [[STAYS, p] for p in [(780, 580), (740, 580, 0.8), (700, 580, 0.6), (660, 580, 0.8),
                          (620, 580), (560, 580)]],
    # Someone taller hides the standing person until they are lost, then moves aside.
    [[(700, 700)]] * 6 + [[(660, 700), (*STAYS, 0.7)]] * 2 + [[(600, 700), STAYS]] * 4,
])
def test_coming_out_from_behind_someone_is_not_approaching(frames):
    tracker = _approach_tracker()
    assert len(_walk(tracker, [[(700, h)] for h in (300, 400, 500, 600)])) == 1
    assert _walk(tracker, [[STAYS]] * 10 + frames, 2) == []


def test_newcomer_passing_behind_someone_still_counts_from_far_away():
    tracker = _approach_tracker()
    _walk(tracker, [[(700, h)] for h in (300, 400, 500, 600)] + [[STAYS]] * 10)
    coming = [(900, 300), (820, 360), (740, 420, 0.8), (660, 480, 0.8), (580, 540), (500, 560)]
    fired = _walk(tracker, [[STAYS, p] for p in coming], 7)
    assert [now for now, _ in fired] == [9.0]
    assert tracker.last_event["growth"] == 0.8


def _sizes(tracker, sizes, start=0.0):
    """One person 0.5 s apart, given as (height, width); return time and `returning` per event."""
    events = [(start + i * 0.5, tracker.update(
        _person((500 - w // 2, 1000 - h, 500 + w // 2, 1000)), start + i * 0.5))
        for i, (h, w) in enumerate(sizes)]
    return [(now, e["returning"]) for now, e in events if e and e["event"] == "zone_dwell"]


ARRIVES = [(300, 120), (400, 160), (500, 200), (600, 240), (800, 320)]
STANDS = [(800, 320)] * 12


def test_greeted_person_who_backs_off_and_comes_again_is_returning():
    tracker = _approach_tracker()
    assert _sizes(tracker, ARRIVES + STANDS) == [(1.0, False)]
    # Backs off without ever leaving the zone, stays there, then walks up again.
    assert _sizes(tracker, [(600, 240)] + [(500, 200)] * 6, 8.5) == []
    assert _sizes(tracker, [(600, 240), (720, 290), (800, 320)] + STANDS, 12) == [(12.5, True)]
    # Beyond min_height for release_s the zone is cleared, but it is still the same person.
    assert _sizes(tracker, [(600, 240), (450, 180)] + [(300, 120)] * 6, 19.5) == []
    assert _sizes(tracker, ARRIVES[1:] + STANDS, 23.5) == [(24.0, True)]


@pytest.mark.parametrize("poses", [
    [(520, 340)],  # bends down: lower, no narrower
    [(780, 180)],  # turns sideways: narrower, no lower
    [(780, 180), (520, 340)],  # one after the other
    [(660, 260)],  # half a step back
])
def test_changing_pose_is_not_coming_back(poses):
    tracker = _approach_tracker()
    _sizes(tracker, ARRIVES + STANDS)
    moves = []
    for h, w in poses * 3:
        halfway = ((800 + h) // 2, (320 + w) // 2)
        moves += [halfway] + [(h, w)] * 4 + [halfway] + [(800, 320)] * 3
    assert _sizes(tracker, moves, 8.5) == []


def test_target_lost_for_exactly_release_s_is_not_coming_back():
    tracker = _approach_tracker()
    _sizes(tracker, ARRIVES + STANDS)  # Last seen at 8.0, always close.
    for now in (8.5, 9, 9.5):
        tracker.update({"objects": []}, now)
    assert _sizes(tracker, STANDS, 10) == []


def test_coming_back_during_the_cooldown_is_not_fired_late():
    tracker = _approach_tracker(cooldown_s=10)
    assert _sizes(tracker, ARRIVES + [(500, 200)] * 3 + STANDS * 3) == [(1.0, False)]


def _from_the_side(tracker, xs, start=0.0, height=900):
    """One close person moving sideways, 0.25 s apart; return time and `returning` per event."""
    events = [(start + i * 0.25, tracker.update(_crowd((x, height)), start + i * 0.25))
              for i, x in enumerate(xs)]
    return [(now, e["returning"]) for now, e in events if e and e["event"] == "zone_dwell"]


DESK = [60] * 8  # Beside the zone, too close to grow when stepping into it.
STEPS_IN = [200, 340, 480]


def _desk_tracker(**settings):
    return _approach_tracker(**{"roi": [0.3, 0, 1, 1], **settings})


def test_stepping_in_from_the_side_fires_once_after_stopping():
    tracker = _desk_tracker()
    assert _from_the_side(tracker, DESK + STEPS_IN + [500] * 40) == [(3.25, False)]
    assert tracker.last_event["growth"] == 0
    # Back to the desk and out again: still in the picture, so known to be the same person.
    assert _from_the_side(tracker, [340, 200] + DESK * 2, 12.75) == []
    assert _from_the_side(tracker, STEPS_IN + [500] * 8, 17.25) == [(18.5, True)]


@pytest.mark.parametrize("step", [60, 120, 180])
def test_crossing_close_by_without_stopping_does_not_fire(step):
    tracker = _desk_tracker()
    assert _from_the_side(tracker, DESK + list(range(60, 960, step))) == []
    assert _from_the_side(tracker, list(range(960, 60, -step)) + DESK, 10) == []


def test_stopping_is_judged_by_body_height_not_by_picture_width():
    # Half as tall means twice as far: the same walk covers half as much of the picture.
    tracker = _desk_tracker()
    assert _from_the_side(tracker, list(range(60, 960, 30)), height=450) == []
    assert _from_the_side(tracker, [60, 200, 340, 480] + [500, 480] * 4, 10, height=450)


@pytest.mark.parametrize("stops, fired", [(0, 0), (6, 1)])
def test_walking_straight_away_is_not_stopping(stops, fired):
    # Away from the camera the picture hardly moves sideways; only the height tells.
    tracker = _desk_tracker()
    walk = [(x, 900) for x in DESK + STEPS_IN] + [(500, h) for h in range(800, 500, -100)]
    walk += [(500, 600)] * stops or [(500, 520), (500, 440), (500, 360)]
    events = [tracker.update(_crowd(p), i * 0.25) for i, p in enumerate(walk)]
    assert sum(e is not None for e in events) == fired


def test_someone_found_again_in_the_zone_did_not_come_from_the_side():
    # Lost by the detector for longer than release_s, in the middle of a conversation.
    tracker = _desk_tracker()
    _from_the_side(tracker, DESK + STEPS_IN + [500] * 20)
    for i in range(12):
        tracker.update({"objects": []}, 8 + i * 0.25)
    assert _from_the_side(tracker, [500] * 20, 11) == []


def test_growth_starts_over_for_each_visit_to_the_zone():
    tracker = _desk_tracker()
    assert len(_walk(tracker, [[(500, h)] for h in (300, 400, 500, 600)])) == 1
    # Stays in view beside the zone, then only crosses it: the first approach is over.
    away = [[(x, 600)] for x in (380, 200)] + [[(100, 600)]] * 8
    assert _walk(tracker, away + [[(x, 600)] for x in (290, 480, 670, 860)], 2) == []


def test_backing_off_is_not_stepping_in_from_the_side():
    tracker = _desk_tracker()
    _from_the_side(tracker, DESK + STEPS_IN + [500] * 20)
    # A sway across the edge, back within release_s, then steps back and stands there.
    assert _from_the_side(tracker, [380, 290, 380, 480] + [500] * 4, 8) == []
    assert _sizes(tracker, [(900, 80), (700, 62), (600, 53)] + [(500, 44)] * 12, 10) == []


def test_coming_from_the_side_counts_for_one_event_only():
    tracker = _desk_tracker()
    assert len(_from_the_side(tracker, DESK + STEPS_IN + [500] * 8, height=500)) == 1
    # Below min_height for release_s, then a little closer again: never left to the side.
    assert _walk(tracker, [[(500, h)] for h in [420] + [340] * 6 + [400] * 8], 5) == []


ALONE = [[(700, h)] for h in (300, 400, 500, 600)] + [[STAYS]] * 4  # 4 s
JOINS = [(x, 600) for x in (100, 100, 240, 380, 450, 450, 450, 450)]  # 4 s


def test_joining_someone_from_the_side_is_not_a_new_arrival():
    tracker = _desk_tracker()
    assert len(_walk(tracker, ALONE)) == 1
    assert _walk(tracker, [[STAYS, p] for p in JOINS], 4) == []
    # Out beside the zone for longer than release_s and back: still the same group.
    away = JOINS[::-1] + [(100, 600)] * 4
    assert _walk(tracker, [[STAYS, p] for p in away + JOINS], 8) == []
    # Nor is the one who stays behind greeted once the other has gone.
    assert _walk(tracker, [[JOINS[-1]]] * 12, 18) == []
    assert tracker.state == "active" and tracker.since < 1


@pytest.mark.parametrize("joins", [
    ALONE + [[STAYS, p] for p in JOINS],  # from the side, while the other one stands there
    # Walks up right behind the other one, during the cooldown.
    [[*a, (450, h)] for a, h in zip(ALONE, (300, 300, 300, 360, 430, 500, 600, 600))],
])
def test_someone_no_event_was_about_is_not_returning(joins):
    tracker = _desk_tracker()
    assert len(_walk(tracker, joins)) == 1
    # The other one leaves; this one backs off and walks up again, twice.
    start = len(joins) * 0.5
    again = [(600, 240)] * 6 + [(500, 200)] + [(400, 160)] * 4 + [(500, 200), (600, 240)]
    assert [back for _, back in _sizes(tracker, again * 2, start)] == [False, True]


def test_someone_covered_for_a_moment_is_still_company():
    tracker = _desk_tracker()
    assert len(_walk(tracker, ALONE)) == 1
    covered = [[STAYS, p] for p in JOINS[:4]] + [[JOINS[-1]]] * 3
    assert _walk(tracker, covered + [[STAYS, JOINS[-1]]] * 6, 4) == []


def test_next_visitor_from_the_side_fires_once_the_last_one_has_left():
    tracker = _desk_tracker(roi=[0.3, 0, 0.9, 1])
    assert len(_walk(tracker, ALONE)) == 1
    # The first one goes off to the right while the next steps in from the left, less than
    # release_s apart: the zone never became empty.
    passing = [[(850, 600), (100, 600)]] + [[(950, 600), (x, 600)] for x in (240, 400)]
    fired = _walk(tracker, passing + [[(950, 600), (500, 600)]] * 6, 4)
    assert [now for now, _ in fired] == [6.5]
    assert tracker.since < 1 and tracker.last_event["count"] == 1


def test_newcomers_need_approach_to_be_told_apart():
    tracker = _approach_tracker(approach=0)
    assert len(_walk(tracker, [[STAYS]] * 12)) == 1
    assert _walk(tracker, [[STAYS, p] for p in COMING], 6) == []


def test_malformed_or_filtered_detections_do_not_count():
    tracker = ZoneTracker()
    objects = [None, {}, {**PERSON, "name": "cat"}, {**PERSON, "confidence": 0.299},
               {**PERSON, "confidence": float("nan")}, {**PERSON, "position": [2, 0]},
               {**PERSON, "position": [False, 0]}, {**PERSON, "position": [0]}]
    assert tracker.update({"objects": objects}, 0) is None
    assert tracker.state == "idle"


@pytest.mark.parametrize("field, bad", [
    ("zone_name", "  "), ("labels", []), ("labels", "person"), ("labels", ["car", ""]),
    ("roi", [0, 0, 1]), ("roi", [-0.1, 0, 1, 1]), ("roi", [0, 0, 1, 1.1]),
    ("roi", [0.2, 0, 0.219, 1]), ("roi", [0, 0.7, 1, 0.6]), ("roi", [0, 0, 1, 0.01]),
    ("min_confidence", -0.1), ("min_overlap", 1.1), ("min_overlap", float("nan")),
    ("dwell_s", 0.19), ("dwell_s", 60.1), ("release_s", 0), ("release_s", 61),
    ("cooldown_s", -1), ("cooldown_s", 600.1), ("cooldown_s", float("inf")), ("cooldown_s", "1"),
    ("wake_priority", True), ("wake_priority", 2), ("wake_priority", 0.5),
    ("anchor", "foot"), ("anchor", None), ("min_height", 1.1), ("approach", -0.1), ("approach", 2.1),
])
def test_invalid_config_is_rejected_atomically(field, bad):
    plugin = ZoneWatchPlugin({}, _FakeExecutor())
    before = plugin.dispatch("info", {})["config"]
    with pytest.raises(ValueError, match=field):
        plugin.dispatch("config", {"zone_name": "changed", field: bad})
    assert plugin.dispatch("info", {})["config"] == before


@pytest.fixture
def executor(monkeypatch):
    def create_timer(node, period, callback):
        node.period, node.tick = period, callback

    create_publisher = _FakeNode.create_publisher

    def publisher(node, msg_type, topic, qos):
        pub = create_publisher(node, msg_type, topic, qos)
        pub.qos = qos
        return pub

    monkeypatch.setattr(_FakeNode, "create_timer", create_timer, raising=False)
    monkeypatch.setattr(_FakeNode, "create_publisher", publisher)
    return _FakeExecutor()


def test_bundle_dispatch_wiring_and_timer(executor, monkeypatch):
    from main import PerceptionBundle

    plugins = {"echo_cancellation": {"enabled": False}, "audio_mixer": {"enabled": False}}
    assert not PerceptionBundle({"plugins": plugins}, executor).owns("zone_watch")
    plugins["zone_watch"] = {"enabled": True, "dwell_s": 0.5}
    bundle = PerceptionBundle({"plugins": plugins}, executor)
    tool, = bundle.get_all_tools()
    assert (tool["name"], tool["type"], tool["multiInstance"]) == ("zone_watch", "processor", True)
    assert tool["configSchema"]["properties"]["roi"]["scope"] == "instance"
    schema = tool["inputSchema"]
    assert list(schema["x-action-params"]) == schema["properties"]["action"]["enum"]
    assert schema["x-action-params"]["start"]["required"] == ["input_topic"]
    args = {"instance_id": "front", "input_topic": TOPIC}
    preview = bundle.dispatch("zone_watch", {"action": "info", **args})
    assert preview["state"] == "idle" and not _FakeNode.instances
    started = bundle.dispatch("zone_watch", {"action": "start", **args})
    node, = executor.nodes
    sub, = node.subscriptions
    pub, = node.publishers
    assert sub.topic == TOPIC and pub.topic == TOPIC + "/zone_events"
    assert preview["topic_out"] == started["topic_out"] == [
        {"topic": pub.topic, "format": "data/json"}]
    assert (sub.qos.reliability, sub.qos.durability) == ("best_effort", "volatile")
    assert (pub.qos.reliability, pub.qos.depth) == ("reliable", 10)
    assert node.period == 0.25

    clock = SimpleNamespace(monotonic=lambda: now, time=lambda: 1000 + now)
    monkeypatch.setattr(zone_watch, "time", clock)
    for now in (0, 0.5, 1):
        sub.callback(SimpleNamespace(data=json.dumps(HIT)))
    now = 2.4
    sub.callback(SimpleNamespace(data="not json"))
    now = 2.75
    node.tick()
    dwell, cleared = map(json.loads, pub.messages)
    assert dwell["priority"] == 1 and cleared["reason"] == "input_timeout"
    info = bundle.dispatch("zone_watch_info", {"instance_id": "front"})
    assert info["topic_out"] == started["topic_out"]
    assert (info["hit_count"], info["dwell_count"], info["last_event"]) == (3, 1, cleared)
    bundle.shutdown()
    assert node.destroyed and not executor.nodes


def test_core_canvas_metadata_is_not_configuration(executor):
    plugin = ZoneWatchPlugin({}, executor)
    args = {"_trace_id": "test", "camera_info": {TOPIC: {}}, "input_bindings": [],
            "control_interface": {}, "control_interfaces": {}, "scan_info": {}, "added_later": 1,
            "input_topic": TOPIC, "input_topics": [TOPIC, TOPIC]}
    plugin.dispatch("config", {**args, "cooldown_s": 600})
    started = plugin.dispatch("start", {**args, "dwell_s": 1})
    assert started["state"] == "running"
    assert started["config"]["cooldown_s"] == 600 and started["config"]["dwell_s"] == 1
    assert args.keys().isdisjoint(started["config"])
    plugin.shutdown()


def test_single_plural_input_resolves_the_same_instance(executor):
    plugin = ZoneWatchPlugin({}, executor)
    started = plugin.dispatch("start", {"input_topics": [TOPIC]})
    assert executor.nodes[0].subscriptions[0].topic == TOPIC
    assert started["topic_out"][0]["topic"] == TOPIC + "/zone_events"
    plugin.dispatch("stop", {"input_topic": TOPIC})
    assert not executor.nodes


@pytest.mark.parametrize("args", [
    {"input_topics": [TOPIC, "/side/objects"]},
    {"input_topic": TOPIC, "input_topics": [TOPIC, "/side/objects"]},
    {"input_topic": TOPIC, "input_topics": ["/side/objects"]},
    {"input_topics": TOPIC}, {"input_topics": [TOPIC, None]}, {"input_topics": [" "]},
])
def test_rejects_ambiguous_or_invalid_input_topics(executor, args):
    plugin = ZoneWatchPlugin({}, executor)
    with pytest.raises(ValueError, match="input_topics"):
        plugin.dispatch("start", args)
    assert not executor.nodes


def test_instances_config_restart_and_idempotent_stop(executor):
    plugin = ZoneWatchPlugin({}, executor)
    front = {"instance_id": "front", "input_topic": TOPIC}
    with pytest.raises(ValueError, match="input_topic"):
        plugin.dispatch("start", {"instance_id": "front"})
    plugin.dispatch("config", {"instance_id": "front", "labels": [" Bag "], "dwell_s": 1})
    assert not executor.nodes
    started = plugin.dispatch("start", {**front, "dwell_s": 0.2, "camera_info": {}})
    assert started["config"]["dwell_s"] == 0.2 and started["config"]["labels"] == ["bag"]
    assert plugin.dispatch("start", front) == started
    plugin.dispatch("start", {"input_topic": "/side/objects"})
    first, second = executor.nodes
    plugin.dispatch("config", {"instance_id": "front", "roi": [0.1, 0.1, 0.12, 0.12]})
    with pytest.raises(ValueError, match="roi"):
        plugin.dispatch("start", {**front, "roi": [0, 0, 2, 1]})
    instances = plugin.dispatch("info", {})["instances"]
    assert instances["front"]["config"]["roi"] == [0.1, 0.1, 0.12, 0.12]
    assert instances["/side/objects"]["config"]["labels"] == ["person"]
    plugin.dispatch("start", {**front, "input_topic": "/other/objects"})
    assert first.destroyed and len(executor.nodes) == 2
    for _ in range(2):
        assert plugin.dispatch("stop", {"instance_id": "front"})["state"] == "idle"
    assert executor.nodes == [second]
    plugin.shutdown()
    assert second.destroyed and not executor.nodes
    assert plugin.dispatch("info", {})["instances"] == {}


def test_stop_disposes_the_node_without_holding_the_callback_lock(executor, monkeypatch):
    plugin = ZoneWatchPlugin({}, executor)
    plugin.dispatch("start", {"input_topic": TOPIC})
    instance = plugin._instances[TOPIC]
    node, = executor.nodes
    dispose, finished = zone_watch.dispose_node, []

    def dispose_during_callback(target, disposed):
        # The executor thread may be inside this node's callback while stop() runs.
        callback = threading.Thread(target=node.tick, daemon=True)
        callback.start()
        callback.join(2)
        finished.append(not callback.is_alive())
        dispose(target, disposed)

    monkeypatch.setattr(zone_watch, "dispose_node", dispose_during_callback)
    plugin.dispatch("stop", {"input_topic": TOPIC})
    assert finished == [True]
    assert node.destroyed and not executor.nodes and instance.node is None


def test_failed_start_does_not_leave_a_ghost_instance(executor, monkeypatch):
    plugin = ZoneWatchPlugin({}, executor)

    def fail(node):
        executor.nodes.append(node)
        raise RuntimeError("registration failed")

    monkeypatch.setattr(executor, "add_node", fail)
    with pytest.raises(RuntimeError, match="registration failed"):
        plugin.dispatch("start", {"input_topic": TOPIC})
    assert _FakeNode.instances[-1].destroyed and not executor.nodes
    assert plugin.dispatch("info", {})["state"] == "idle"
