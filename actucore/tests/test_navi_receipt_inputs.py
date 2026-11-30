"""Receipt budgets and immutable acquisition identity at the public snapshot."""
import json
from types import SimpleNamespace

import pytest

from plugins.navi import plugin
from test_navi_timing import card_and_clock, depth_input, detector_input, scene
from test_navi_compensation_inputs import velocity


@pytest.mark.parametrize("mapped", [False, True])
def test_first_receipt_survives_delay_and_replay(monkeypatch, mapped):
    card, clock = card_and_clock(monkeypatch, mapped=mapped)
    card._config.max_obs_age_ms = 500
    clock[0] = 1800
    monkeypatch.setattr(plugin.time, "monotonic", lambda: (clock[0] + 10000.1) / 1000)
    ns = 1000 * 10**6
    depth_input(card, ns, 3000)
    detector_input(card, ns)
    clock[0] = 1850
    depth_input(card, ns, 200)
    detector_input(card, ns)
    depth = scene(card)
    assert depth is not None and depth["frame_id"] == 1800
    assert depth["received_tick_ms"] == 11800 and depth["map"][0, 0] == 3.
    assert depth.get("capture_ms") == (1000 if mapped else None)
    pair = depth["target_observation"]
    assert pair.capture_ms == (1000 if mapped else None)
    assert pair.observation_ms == pair.metric_receipt_ms == pair.visibility_receipt_ms == 1800
    assert pair.metric_receipt_tick_ms == pair.visibility_receipt_tick_ms == 11800
    clock[0] = 2301
    assert scene(card) is None


@pytest.mark.parametrize("mapped", [False, True])
@pytest.mark.parametrize("break_at", [None, "empty", "new target"])
def test_fast_detector_and_delayed_metric_have_independent_receipts(monkeypatch, mapped, break_at):
    card, clock = card_and_clock(monkeypatch, mapped=mapped)
    card._config.max_obs_age_ms = 500
    for receipt in range(1100, 2001, 100):
        clock[0] = receipt
        ns = (receipt - 100) * 10**6
        if receipt == 1400 and break_at is not None:
            objects = [] if break_at == "empty" else [dict(name="table", position=[0, 0], confidence=.99)]
            card._on_string("objects", SimpleNamespace(data=json.dumps(
                dict(objects=objects, source_stamp_ns=ns, source_frame_id="front_optical"))))
        else:
            detector_input(card, ns)
        if receipt == 1800:
            depth_input(card, 1000 * 10**6, 3000)
        if receipt >= 1800:
            pair = scene(card).get("target_observation")
            if break_at is not None:
                assert pair is None
                continue
            assert pair.detections["source_stamp_ns"] == 1000 * 10**6
            assert pair.detector_receipt_ms == 1100
            assert pair.visibility_receipt_ms == receipt
            assert pair.metric_receipt_ms == pair.observation_ms == 1800
            assert pair.crop_for(card._objects["objects"][0]) is not None
    clock[0] = 2301
    detector_input(card, 2200 * 10**6)
    assert scene(card) is None


def test_legacy_driver_still_registers_connected_motion(monkeypatch):
    card, clock = card_and_clock(monkeypatch)
    card._adopt_odom_interface(dict(schema="motus.odom/1", rate_hz=10, timing={"stamp_source": "robot"}))
    for stamp in range(900, 1801, 100):
        velocity(card, clock, stamp)
    depth_input(card, 1000 * 10**6, 3000)
    candidate = scene(card)["compensation"]
    assert candidate.reference_pose.x - candidate.capture_pose.x == pytest.approx(.16)
    clock[0] = 2401
    depth_input(card, 1600 * 10**6, 3000)
    _, depth, odom = card.observation(with_capture_timing=True)
    assert depth is not None and "compensation" not in depth and odom is None


def test_duplicate_stamped_summary_keeps_first_receipt(monkeypatch):
    card, clock = card_and_clock(monkeypatch)
    summary = SimpleNamespace(data=json.dumps(dict(source_stamp_ns=1000 * 10**6, bands={})))
    clock[0] = 1800
    card._on_string("depth_summary", summary)
    clock[0] = 1850
    card._on_string("depth_summary", summary)
    assert scene(card)["frame_id"] == 1800


@pytest.mark.parametrize("basis", ["received", "robot"])
def test_odom_receipt_admission_keeps_old_source_and_original_tick(monkeypatch, basis):
    card, clock = card_and_clock(monkeypatch)
    card._adopt_odom_interface(dict(schema="motus.odom/1", rate_hz=10, timing={"stamp_source": basis}))
    monkeypatch.setattr(plugin.time, "monotonic", lambda: (clock[0] + 10000.1) / 1000)
    packet = SimpleNamespace(data=json.dumps(dict(schema="motus.odom/1", stamp_ms=1000,
                                                  twist=[.2, 0., None, None, None, 0.])))
    for stamp in (1800, 1850):
        clock[0] = stamp
        card._on_string("odom", packet)
    _, _, odom = card.observation(with_capture_timing=True)
    assert odom["received_ms"] == 1800 and odom["received_tick_ms"] == 11800
    assert odom["source_sample_id"] == odom["speed_observation_ms"] == 1000
    assert odom["vx"] is None and "velocity_timeline" not in odom
    clock[0] = 2301
    assert card.observation()[2] is None


def test_pose_only_replay_cannot_renew_first_odom_receipt(monkeypatch):
    card, clock = card_and_clock(monkeypatch)
    card._adopt_odom_interface(dict(schema="motus.odom/1", rate_hz=10, timing={"stamp_source": "robot"}))
    packet = SimpleNamespace(data=json.dumps(dict(schema="motus.odom/1", stamp_ms=1000, frame="body",
        pose=dict(stamp_ms=1000, frame_id="map", child_frame_id="body", position=[0., 0., 0.],
                  quaternion=[0., 0., 0., 1.]))))
    for stamp in (1010, 1050):
        clock[0] = stamp
        card._on_string("odom", packet)
    assert card.observation(with_capture_timing=True)[2]["received_ms"] == 1010


def test_corroboration_updates_tracked_visibility_once_without_resampling_range(monkeypatch):
    from plugins.navi.track import Tracker
    card, clock = card_and_clock(monkeypatch, mapped=False)
    tracker = Tracker()
    ns = 1000 * 10**6
    detector_input(card, ns)
    clock[0] = 1250
    depth_input(card, ns, 3000)

    def observe():
        objects, depth, odom, receipt = card._observation_snapshot(with_capture_timing=True)
        return tracker.step(detections=objects, depth=depth, target_observation=depth.get("target_observation"),
                            target="chair", config=card._config, ego=(0., 0., 0.), dt=.1, receipt_ms=receipt)

    first = observe().measured_point
    assert first.metric_receipt_ms == 1250 and first.visibility_receipt_ms == 1005
    clock[0] = 1300
    detector_input(card, 1200 * 10**6)
    track = observe()
    fix = track.measured_point
    assert fix.revision is first.revision
    assert fix.metric_receipt_ms == first.metric_receipt_ms
    assert fix.metric_receipt_tick_ms == first.metric_receipt_tick_ms
    assert fix.visibility_receipt_ms == fix.visibility_receipt_tick_ms == 1300
    assert fix.observation_ms == 1250 and track.measured_range_m is None


def test_receipt_velocity_history_covers_high_rate_delay(monkeypatch):
    card, clock = card_and_clock(monkeypatch, mapped=False)
    for stamp in range(1000, 5010, 10):
        velocity(card, clock, stamp)
    _, _, odom = card.observation(with_capture_timing=True)
    receipts = [row[0] for row in odom["velocity_history"]]
    assert 4200 in receipts and receipts[-1] == 5000
    assert 1990 <= receipts[0] <= 2000


def test_wall_clock_step_cannot_revive_silent_sensor_receipts(monkeypatch):
    card, clock = card_and_clock(monkeypatch)
    tick = [2000]
    monkeypatch.setattr(plugin.time, "monotonic", lambda: (tick[0] + .01) / 1000)
    clock[0] = 1800
    depth_input(card, 1000 * 10**6, 3000)
    detector_input(card, 1000 * 10**6)
    velocity(card, clock, 1800)
    tick[0] = 2550
    clock[0] = 1850
    assert card.observation(with_capture_timing=True) == (None, None, None)


def test_driver_receive_time_is_an_entrance_bound_on_both_depths(monkeypatch):
    card, clock = card_and_clock(monkeypatch)
    # Some cameras declare both a mapped host clock and driver-ingress semantics.
    card._depth_vendor["timestamp_source"] = "driver_receive"
    card._pair_clock_mapped = card._pair_compensation_mapped = False
    clock[0] = 1800
    ns = 1000 * 10**6
    depth_input(card, ns, 3000)
    detector_input(card, ns)
    depth = scene(card)
    pair = depth["target_observation"]
    for sample in (depth, pair.depth):
        assert sample.get("capture_ms") is None
        assert sample["obstacle_driver_ms"] == 1000
        assert sample["frame_id"] == 1800
    assert pair.depth_observation_ms == 1000 and pair.capture_ms is None


@pytest.mark.parametrize("source", ["capture", "driver_receive", "unmapped"])
def test_retained_metric_preserves_its_geometry_clock_independently_of_receipt(monkeypatch, source):
    from plugins.navi import odom
    from plugins.navi.track import Tracker

    card, clock = card_and_clock(monkeypatch, mapped=source == "capture")
    if source == "driver_receive":
        card._depth_vendor["timestamp_source"] = "driver_receive"
    origin = odom.PlanarPose(1000, ("map",), 0., 0., 0.)
    current = odom.PlanarPose(1800, ("map",), .16, 0., 0.)
    card._obstacle_poses.extend([(1000 * 10**6, origin), (1800 * 10**6, current)])
    ns = 1000 * 10**6
    clock[0] = 1750
    detector_input(card, ns)
    clock[0] = 1800
    depth_input(card, ns, 3000)
    objects, depth, _, received = card._observation_snapshot(with_capture_timing=True)
    pair = depth["target_observation"]
    track = Tracker().step(detections=objects, target="chair", config=card._config, depth=depth,
                           target_observation=pair, ego=(.2, 0., 0.), dt=.1, receipt_ms=received,
                           odom=dict(vx=.2, vy=0., wz=0., received_ms=1800, obstacle_pose=current))
    point = track.measured_point
    assert point.point[0] == pytest.approx(3.)
    assert point.metric_receipt_ms == 1800 and point.observation_ms == 1750
    assert point.capture_ms == (1000 if source == "capture" else None)
    assert point.geometry_ms == (1750 if source == "unmapped" else 1000)
    assert point.geometry_receipt_only == (source == "unmapped")
    if source != "unmapped":
        assert point.geometry_pose == origin
        assert track.range_m == pytest.approx(2.84)
    else:
        assert point.geometry_pose is None
