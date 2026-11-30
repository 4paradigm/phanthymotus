"""Inputs accepted before source pairing retain their navigation behavior."""
import json
import math
import zlib
from types import SimpleNamespace

import numpy as np
import pytest

from plugins.navi import plugin


class InputNode:
    def __init__(self, depth_topic, summary):
        self.depth_topic = depth_topic
        self.summary = summary
        self.subscriptions = {}

    def get_topic_names_and_types(self):
        return [(self.depth_topic, ["std_msgs/msg/String" if self.summary else "sensor_msgs/msg/CompressedImage"])]

    def create_subscription(self, _type, topic, callback, _qos, **_kwargs):
        self.subscriptions[topic] = callback

    def create_timer(self, _interval, callback, **_kwargs):
        return callback

    def destroy_timer(self, _timer):
        pass


def input_card(monkeypatch, *, summary=False, hardware=False, calibration="full", mapped=False):
    clock = [1000]
    monkeypatch.setattr(plugin.time, "time", lambda: (clock[0] + .01) / 1000)
    monkeypatch.setattr(plugin.time, "monotonic", lambda: (clock[0] + .01) / 1000)
    objects_topic = "/front/jpeg/objects"
    depth_topic = ("/front/jpeg/visual_depth_summary" if summary else
                   "/front/depth" if hardware else "/front/jpeg/visual_depth")
    node = InputNode(depth_topic, summary)
    card = plugin.NaviPlugin({}, executor=None)
    card._executor = object()
    monkeypatch.setattr(card, "_open_publisher", lambda: setattr(card, "_node", node))
    declarations = {topic: dict(schema="motus.camera/1", id="front", topic=topic,
        width=640, height=480, K=[420, 0, 320, 0, 420, 240, 0, 0, 1],
        distortion_model="pinhole", D=[], half_fov_rad=math.atan(640 / 840),
        pipeline=["camera", stage]) for topic, stage in
        ((objects_topic, "perception/vop"), (depth_topic, "perception/visual_depth"))}
    if calibration == "fov_only":
        # Bumi's aligned RGB/depth declarations before runtime intrinsics arrive.
        for entry in declarations.values():
            entry.update(K=None, D=None, distortion_model="unknown")
    elif calibration == "distorted":
        # The existing driver represents a nonzero Brown distortion as unknown,
        # retaining the same optical id, K and D for aligned RGB/depth outputs.
        for entry in declarations.values():
            entry.update(distortion_model="unknown", D=[-.02, .01, 0., 0., 0.])
    elif calibration == "absent":
        declarations = {}
    if mapped:
        for entry in declarations.values():
            entry["vendor"] = dict(timestamp_semantics="source_capture_mapped", clock_reference=dict(
                clock_id="host_realtime", timestamp_basis="host_realtime", domain_id="boot1"))
    assert card.dispatch("navi", {"action": "start", "input_topics": [objects_topic, depth_topic],
                                  "camera_info": declarations})["state"] == "running"
    packets = []
    card._publisher = SimpleNamespace(publish=lambda message: packets.append(json.loads(message.data)))
    return card, clock, packets, node, objects_topic, depth_topic


def input_objects(fixture, *, target="chair", empty=False, neighbors=False, source=None):
    card, clock, packets, node, topic, _ = fixture
    payload = dict(timestamp=clock[0] / 1000, count=0 if empty else 1,
        objects=[] if empty else [dict(name=target, confidence=.99, position=[0., 0.],
                                      bbox=[220, 120, 420, 360])])
    if neighbors:
        payload["objects"].append(dict(name="table", confidence=.99,
            position=[.7 if neighbors == "right" else -.7, 0.],
            bbox=[460, 120, 620, 360] if neighbors == "right" else [20, 120, 180, 360]))
        payload["count"] += 1
    if source is not None:
        payload["source_stamp_ns"] = source
    node.subscriptions[topic](SimpleNamespace(data=json.dumps(payload)))


def input_depth(fixture, distance=3., *, summary=False, source=None):
    card, clock, packets, node, _, topic = fixture
    if summary:
        payload = dict(timestamp=clock[0] / 1000,
                       nearest_by_region={band: distance for band in ("left", "center", "right")})
        message = SimpleNamespace(data=json.dumps(payload))
    else:
        values = np.full((480, 640), round(distance * 1000), dtype="<u2")
        sec, nanosec = divmod(source or 0, 10**9)
        message = SimpleNamespace(data=zlib.compress(values.tobytes()), header=SimpleNamespace(
            stamp=SimpleNamespace(sec=sec, nanosec=nanosec), frame_id=""))
    node.subscriptions[topic](message)


def input_tick(fixture):
    card = fixture[0]
    card._tick()
    card._dispatch_command()
    return card._last_decision


@pytest.mark.parametrize("target", ["person", "chair"])
@pytest.mark.parametrize("neighbors", [False, True, "new", "moved"])
def test_one_detector_miss_keeps_established_range_and_wire_motion_until_new_depth(monkeypatch, target, neighbors):
    fixture = input_card(monkeypatch)
    card, clock, packets, *_ = fixture
    card._state.target = target
    for tick in range(8):
        clock[0] = 1000 + tick * 100
        if tick in (0, 5):
            input_depth(fixture)
        input_objects(fixture, target=target, empty=tick == 1,
                      neighbors=("right" if tick == 1 else True) if neighbors == "moved" else
                      neighbors is True or neighbors == "new" and tick == 1)
        before = len(packets)
        result = input_tick(fixture)
        assert result.status == "approaching", (tick, result.reason)
        assert len(packets) > before and packets[-1]["values"][0] > 0, tick
        track = card._state.tracker.track
        assert track.navigation_range_known, tick
        if tick < 5:
            # The miss may prevent reusing pixels, but does not erase a valid
            # measurement of this track or make its acquisition younger.
            assert track.measured_point.metric_receipt_ms == 1000
            assert track.measured_point.capture_ms is None


@pytest.mark.parametrize("detector_first", [False, True])
def test_depth_summary_still_reports_and_tracks_its_band_distance(monkeypatch, detector_first):
    fixture = input_card(monkeypatch, summary=True)
    card = fixture[0]
    card._state.target = "chair"
    if detector_first:
        input_objects(fixture)
    input_depth(fixture, summary=True)
    if not detector_first:
        input_objects(fixture)
    result = input_tick(fixture)
    assert result.status == "approaching"
    assert result.distance_m == pytest.approx(3.)
    assert card.dispatch("navi", {"action": "list_visible_objects"})["objects"][0]["distance_m"] == pytest.approx(3.)
    pair = card._observation_snapshot(with_capture_timing=True)[1]["target_observation"]
    assert pair.capture_ms is None and pair.depth.get("source_stamp_ns") is None


@pytest.mark.parametrize("calibration", ["fov_only", "distorted", "absent"])
@pytest.mark.parametrize("distance,expected", [(3., "approaching"), (.8, "arrived")])
def test_aligned_hardware_legacy_geometry_still_ranges_and_arrives(monkeypatch, calibration, distance, expected):
    fixture = input_card(monkeypatch, hardware=True, calibration=calibration)
    card = fixture[0]
    card._state.target = "chair"
    input_depth(fixture, distance)
    input_objects(fixture)
    result = input_tick(fixture)
    assert result.distance_m == pytest.approx(distance)
    assert result.status == expected
    assert card.dispatch("navi", {"action": "list_visible_objects"})["objects"][0]["distance_m"] == pytest.approx(distance)
    pair = card._observation_snapshot(with_capture_timing=True)[1]["target_observation"]
    assert pair.capture_ms is None and pair.depth.get("source_stamp_ns") is None


@pytest.mark.parametrize("mapped", [False, True])
def test_optional_source_stamps_do_not_interrupt_low_rate_navigation(monkeypatch, mapped):
    fixture = input_card(monkeypatch, mapped=mapped)
    card, clock, packets, *_ = fixture
    card._state.target = "person"
    for tick in range(16):
        clock[0] = 1000 + tick * 100
        if tick % 5 == 0:
            input_depth(fixture, source=(clock[0] - 33) * 10**6)
        if tick % 2 == 1:
            input_objects(fixture, target="person", source=clock[0] * 10**6)
        before = len(packets)
        result = input_tick(fixture)
        if not tick:
            continue
        assert result.status == "approaching", (tick, result.reason)
        assert len(packets) > before and packets[-1]["values"][0] > 0, tick
        assert card._state.tracker.track.navigation_range_known, tick
        if tick == 1:
            pair = card._observation_snapshot(with_capture_timing=True)[1]["target_observation"]
            assert pair.receipt_associated and pair.capture_ms is None
            assert pair.depth.get("capture_ms") is None
            assert pair.depth["source_stamp_ns"] == 967_000_000
            assert pair.detections["source_stamp_ns"] == 1_100_000_000
