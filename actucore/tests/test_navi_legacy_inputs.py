"""Main Perception messages remain useful without optional acquisition metadata."""

import json
import zlib
from types import SimpleNamespace

import numpy as np
import pytest

from plugins.navi import policy
from plugins.navi.track import Tracker
from test_navi_camera_compat import registered_camera
from test_navi_timing import card_and_clock, scene


def legacy_card(monkeypatch, *, hardware=False, vendors=None):
    card, clock = card_and_clock(monkeypatch, mapped=False,
        depth_topic="/front/depth" if hardware else "/front/jpeg/visual_depth")
    registered_camera(card, *(vendors or ({}, {})))
    # Starting without a robot geometry descriptor selects the existing image controller.
    card._config.local_planning = False
    return card, clock


def objects_input(card, clock, *, source=None, name="chair", box=None, empty=False, items=None, frame=None):
    items = items if items is not None else ([] if empty else [{"name": name, "confidence": .99,
        "position": [0., 0.], "bbox": box or [220, 120, 420, 360]}])
    payload = {"timestamp": clock[0] / 1000, "count": len(items), "objects": items}
    if source is not None:
        payload["source_stamp_ns"] = source
    if frame is not None:
        payload["source_frame_id"] = frame
    card._on_string("objects", SimpleNamespace(data=json.dumps(payload)))
    return payload


def depth_input(card, *, source=None, mm=3000, frame=""):
    sec, nanosec = divmod(source or 0, 10**9)
    card._on_depth_map(SimpleNamespace(
        header=SimpleNamespace(stamp=SimpleNamespace(sec=sec, nanosec=nanosec), frame_id=frame),
        data=zlib.compress(np.full((480, 640), mm, dtype="<u2").tobytes())))


def observe(card, tracker, *, target="chair", dt=.1):
    objects, depth, odom, receipt = card._observation_snapshot(with_capture_timing=True)
    return tracker.step(detections=objects, depth=depth,
        target_observation=(depth or {}).get("target_observation"), target=target,
        config=card._config, ego=(0., 0., 0.), dt=dt, receipt_ms=receipt, odom=odom)


@pytest.mark.parametrize("detector_first", [False, True])
@pytest.mark.parametrize("stamps", [(None, None), (None, 1_000_000_000), (1_000_000_000, None)])
@pytest.mark.parametrize("target", ["chair", "person"])
def test_main_messages_range_and_follow_with_either_callback_order(monkeypatch, detector_first, stamps, target):
    card, clock = legacy_card(monkeypatch)
    detector_source, depth_source = stamps
    if detector_first:
        objects_input(card, clock, source=detector_source, name=target)
    depth_input(card, source=depth_source)
    if not detector_first:
        objects_input(card, clock, source=detector_source, name=target)

    pair = scene(card).get("target_observation")
    assert pair is not None
    assert pair.capture_ms is None and pair.depth.get("capture_ms") is None
    assert pair.detections.get("source_stamp_ns") == detector_source
    assert pair.depth.get("source_stamp_ns") == depth_source
    track = observe(card, Tracker(), target=target)
    assert track is not None and track.navigation_range_known
    assert track.measured_range_m == pytest.approx(3., abs=.02)
    if target == "person":
        assert track.front_fix is not None
    assert card._list_visible_objects()["objects"][0]["distance_m"] == pytest.approx(3., abs=.02)
    objects, depth, odom, receipt = card._observation_snapshot(with_capture_timing=True)
    decision = policy.step(detections=objects, depth=depth, odom=odom, target_observation=pair,
        config=card._config, state=policy.State(target=target), dt=.1, objects_ms=receipt)
    assert decision.distance_m == pytest.approx(3., abs=.02)
    assert decision.values[0] > 0


@pytest.mark.parametrize("target", ["chair", "person"])
def test_main_messages_can_arrive_at_requested_standoff(monkeypatch, target):
    card, clock = legacy_card(monkeypatch)
    card._state.target = target
    decisions = []
    for tick in range(3):
        clock[0] = 1005 + tick * 100
        objects_input(card, clock, name=target)
        depth_input(card, mm=800)
        objects, depth, odom, receipt = card._observation_snapshot(with_capture_timing=True)
        decisions.append(policy.step(detections=objects, depth=depth, odom=odom,
            target_observation=depth.get("target_observation"), config=card._config,
            state=card._state, dt=.1, objects_ms=receipt))
    arrived = next((result for result in decisions if result.status == "arrived"), None)
    assert arrived is not None
    assert arrived.distance_m == pytest.approx(.8, abs=.02)
    assert arrived.values and not any(arrived.values)
    assert card._state.arrived


@pytest.mark.parametrize("detector_phase", [0, 1])
def test_main_vop_5hz_depth_2hz_retains_range_without_redating_pixels(monkeypatch, detector_phase):
    card, clock = legacy_card(monkeypatch)
    tracker = Tracker()
    latest_depth = None
    for tick in range(16):
        clock[0] = 1005 + tick * 100
        if tick % 5 == 0:
            depth_input(card)
            latest_depth = clock[0]
        if tick % 2 == detector_phase:
            objects_input(card, clock)
        track = observe(card, tracker)
        if tick >= detector_phase:
            assert track is not None and track.navigation_range_known, tick
            pair = scene(card)["target_observation"]
            assert pair.depth["frame_id"] == latest_depth
            assert track.measured_point.metric_receipt_ms == latest_depth
            assert pair.capture_ms is None


@pytest.mark.parametrize("interruption", ["empty", "moved", "changed"])
def test_unstamped_depth_cannot_reattach_after_crop_continuity_breaks(monkeypatch, interruption):
    card, clock = legacy_card(monkeypatch)
    tracker = Tracker()
    depth_input(card)
    objects_input(card, clock)
    assert observe(card, tracker).navigation_range_known
    assert card._list_visible_objects()["objects"][0]["distance_m"] == pytest.approx(3.)
    clock[0] += 100
    objects_input(card, clock, empty=interruption == "empty",
        name="table" if interruption == "changed" else "chair",
        box=[20, 120, 180, 360] if interruption == "moved" else None)
    observe(card, tracker)
    clock[0] += 100
    objects_input(card, clock)
    assert (scene(card) or {}).get("target_observation") is None
    track = observe(card, tracker)
    if interruption == "empty":
        # A detector miss does not disprove this track's existing metric fix.
        # It may coast, but the old pixels cannot become a new measurement.
        assert track.navigation_range_known and track.measured_range_m is None
        assert track.measured_point.metric_receipt_ms == 1005
    else:
        assert track is None or not track.navigation_range_known
    assert card._list_visible_objects()["objects"][0]["distance_m"] is None
    depth_input(card, mm=1800)
    assert card._list_visible_objects()["objects"][0]["distance_m"] == pytest.approx(1.8)


@pytest.mark.parametrize("depth_source", [None, 1_000_000_000])
def test_replayed_detector_does_not_refresh_legacy_pair_receipts(monkeypatch, depth_source):
    card, clock = legacy_card(monkeypatch)
    first_detector = objects_input(card, clock)
    depth_input(card, source=depth_source)
    pair = scene(card)["target_observation"]
    clock[0] += 100
    card._on_string("objects", SimpleNamespace(data=json.dumps(first_detector)))
    if depth_source is not None:
        depth_input(card, source=depth_source, mm=800)
    assert scene(card)["target_observation"] is pair
    assert pair.metric_receipt_ms == pair.detector_receipt_ms == 1005
    clock[0] = 1005 + card._config.depth_age_limit_ms
    assert (scene(card) or {}).get("target_observation") is None


def test_depth_after_detector_consumption_adds_range_once_without_another_detection_hit(monkeypatch):
    card, clock = legacy_card(monkeypatch)
    tracker = Tracker()
    objects_input(card, clock)
    track = observe(card, tracker)
    assert track is not None and not track.navigation_range_known
    hits = track.hits
    clock[0] += 20
    depth_input(card)
    assert observe(card, tracker) is track
    assert track.measured_range_m == pytest.approx(3.) and track.hits == hits
    clock[0] += 20
    depth_input(card, mm=2800)
    assert observe(card, tracker) is track
    assert track.measured_range_m == pytest.approx(2.8) and track.hits == hits
    assert observe(card, tracker).measured_range_m is None


def test_source_and_publication_identifiers_are_not_compared_across_domains(monkeypatch):
    card, clock = legacy_card(monkeypatch)
    tracker = Tracker()
    for tick, sourced in enumerate((True, False, True, False)):
        clock[0] = 1005 + tick * 100
        source = (clock[0] - 5) * 10**6 if sourced else None
        depth_input(card, source=source, mm=3000 - tick * 100)
        objects_input(card, clock, source=source)
        track = observe(card, tracker, target="chair")
        assert track is not None and track.measured_range_m == pytest.approx(3. - tick / 10)


@pytest.mark.parametrize("vendors", [
    ({"clock_id": "rgb"}, {"clock_id": "depth"}),
    ({"timestamp_semantics": "source_capture_mapped", "clock_reference": {
        "clock_id": "host_realtime", "timestamp_basis": "host_realtime", "domain_id": "rgb"}}, {}),
    tuple({"timestamp_semantics": "source_capture_mapped", "clock_reference": {
        "clock_id": "host_realtime", "timestamp_basis": "host_realtime", "domain_id": domain}}
          for domain in ("rgb", "depth")),
])
def test_registered_hardware_uses_receipts_when_source_clocks_are_incomparable(monkeypatch, vendors):
    card, clock = legacy_card(monkeypatch, hardware=True, vendors=vendors)
    depth_input(card, source=900_000_000)
    objects_input(card, clock, source=950_000_000)
    pair = scene(card).get("target_observation")
    assert pair is not None and pair.capture_ms is None
    assert pair.depth.get("capture_ms") is None
    assert card._list_visible_objects()["objects"][0]["distance_m"] == pytest.approx(3.)


def test_legacy_pair_expires_and_source_switch_discards_it(monkeypatch):
    card, clock = legacy_card(monkeypatch)
    depth_input(card)
    objects_input(card, clock)
    assert scene(card).get("target_observation") is not None
    clock[0] += card._config.depth_age_limit_ms
    objects_input(card, clock)
    assert scene(card).get("target_observation") is None
    depth_input(card)
    assert scene(card).get("target_observation") is not None
    card._reset_pair_source(("jpeg", "/another/jpeg"))
    objects_input(card, clock)
    assert (scene(card) or {}).get("target_observation") is None


def test_valid_crop_does_not_admit_ambiguous_or_low_confidence_neighbors(monkeypatch):
    card, clock = legacy_card(monkeypatch)
    person = dict(name="person", confidence=.99, position=[0., 0.], bbox=[220, 120, 420, 360])
    chair = dict(name="chair", confidence=.99, position=[-.7, 0.], bbox=[20, 120, 180, 360])
    weak = dict(chair, name="table", confidence=.1)
    depth_input(card)
    objects_input(card, clock, items=[person, dict(person), chair, weak])
    pair = scene(card)["target_observation"]
    current = card._objects["objects"]
    assert [pair.crop_for(obj) is not None for obj in current] == [False, False, True, False]
    assert not observe(card, Tracker(), target="person").navigation_range_known
    clock[0] += 100
    objects_input(card, clock, items=[person, chair])
    pair = scene(card)["target_observation"]
    assert pair.crop_for(card._objects["objects"][0]) is None
    assert pair.crop_for(card._objects["objects"][1]) is not None


def test_target_returns_among_other_objects_without_inheriting_old_pixels(monkeypatch):
    card, clock = legacy_card(monkeypatch)
    tracker = Tracker()
    chair = dict(name="chair", confidence=.99, position=[0., 0.], bbox=[220, 120, 420, 360])
    table = dict(chair, name="table", position=[-.7, 0.], bbox=[20, 120, 180, 360])
    depth_input(card)
    objects_input(card, clock, items=[chair, table])
    assert observe(card, tracker).navigation_range_known
    clock[0] += 100
    objects_input(card, clock, items=[table])
    observe(card, tracker)
    clock[0] += 100
    objects_input(card, clock, items=[chair, table])
    track = observe(card, tracker)
    assert track is not None and track.navigation_range_known
    assert track.measured_range_m is None and track.measured_point.metric_receipt_ms == 1005
    assert scene(card)["target_observation"].crop_for(card._objects["objects"][0]) is None
    depth_input(card)
    assert observe(card, tracker).navigation_range_known


def test_shared_image_identity_does_not_map_conflicting_declared_clocks(monkeypatch):
    vendors = tuple({"timestamp_semantics": "source_capture_mapped", "clock_reference": {
        "clock_id": "host_realtime", "timestamp_basis": "host_realtime", "domain_id": domain}}
        for domain in ("rgb", "depth"))
    card, clock = legacy_card(monkeypatch, vendors=vendors)
    depth_input(card, source=1_000_000_000)
    objects_input(card, clock, source=1_000_000_000)
    pair = scene(card)["target_observation"]
    assert pair.capture_ms is None and pair.depth.get("capture_ms") is None
    assert card._list_visible_objects()["objects"][0]["distance_m"] == pytest.approx(3.)


@pytest.mark.parametrize("detector_frame,depth_frame", [(None, "wrong"), ("wrong", "")])
@pytest.mark.parametrize("source", [None, 1_000_000_000])
def test_any_declared_optical_frame_applies_to_both_inputs_without_hiding_obstacles(
        monkeypatch, detector_frame, depth_frame, source):
    card, clock = legacy_card(monkeypatch, vendors=({"frame_id": "front_optical"}, {}))
    depth_input(card, source=source, frame=depth_frame)
    objects_input(card, clock, source=source, frame=detector_frame)
    result = scene(card)
    assert result["map"][240, 320] == pytest.approx(3.)
    assert result.get("target_observation") is None
