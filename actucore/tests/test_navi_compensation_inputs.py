"""Delayed exposure registration at the real camera and odometry callbacks."""
import json
from types import SimpleNamespace

import pytest

from plugins.navi import depth, odom
from test_navi_timing import card_and_clock, depth_input, detector_input, scene


def velocity(card, clock, stamp, vy=0.):
    clock[0] = stamp
    packet = dict(schema="motus.odom/1", stamp_ms=stamp, frame="body",
                  twist=[.2, vy, None, None, None, 0.])
    card._on_string("odom", SimpleNamespace(data=json.dumps(packet)))


def prepared(monkeypatch, *, mapped=True):
    card, clock = card_and_clock(monkeypatch, mapped=mapped)
    card._config.state_evidence_schema = "motus.state_evidence/1"
    card._config.max_obs_age_ms = 500
    card._adopt_odom_interface(dict(schema="motus.odom/1", rate_hz=10, timing={"stamp_source": "robot"}))
    return card, clock


def test_delayed_snapshot_preserves_raw_range_and_registers_to_measured_reference(monkeypatch):
    card, clock = prepared(monkeypatch)
    for stamp in range(900, 1801, 100):
        velocity(card, clock, stamp)
    ns = 1000 * 10**6
    depth_input(card, ns, 3000)
    detector_input(card, ns)
    observed = scene(card)
    assert observed is not None
    candidate = observed["compensation"]
    pair = observed["target_observation"]
    assert candidate.capture_ms == pair.capture_ms == depth.geometry_ms(observed) == 1000
    assert pair.observation_ms == depth.observation_ms(observed) == 1800
    assert candidate.reference_ms == depth.state_ms(observed) == pair.state_ms == 1800
    assert candidate.reference_pose.x - candidate.capture_pose.x == pytest.approx(.16)
    assert pair.revision is card._target_observation.revision
    assert pair.depth["frame_id"] == observed["frame_id"] == 1800
    assert not observed["map"].flags.writeable and not pair.depth["map"].flags.writeable
    assert pair.depth["map"][200, 300] == 3
    for stamp in range(1900, 2301, 100):
        velocity(card, clock, stamp)
        depth_input(card, ns, 100)
        detector_input(card, ns)
    assert (scene(card) or {}).get("target_observation") is None
    clock[0] += 1
    assert scene(card) is None


@pytest.mark.parametrize("reason", ["gap", "axis", "unmapped", "driver_receive", "legacy", "mount", "future"])
def test_delayed_candidate_requires_connected_registered_inputs(monkeypatch, reason):
    card, clock = prepared(monkeypatch, mapped=reason != "unmapped")
    if reason == "driver_receive":
        card._depth_vendor["timestamp_source"] = "driver_receive"
    if reason == "legacy":
        card._config.state_evidence_schema = None
    if reason == "mount":
        card._binding["body_mount"] = "/mount"
    for stamp in range(900, 1801, 100):
        if reason != "gap" or not 1100 < stamp < 1600:
            velocity(card, clock, stamp, None if reason == "axis" else 0.)
    ns = (1900 if reason == "future" else 1000) * 10**6
    depth_input(card, ns, 3000)
    detector_input(card, ns)
    candidate = (scene(card) or {}).get("compensation")
    if reason == "legacy":
        assert candidate is not None and candidate.capture_ms == 1000
    else:
        assert candidate is None
    if reason == "axis":
        assert card._odom["vy"] is None


def test_absolute_endpoints_do_not_bridge_an_interior_gap():
    def pose(ms):
        return ms * 10**6, odom.PlanarPose(ms, ("map", "body"), ms / 1000, 0., 0.)
    history = tuple(map(pose, (1000, 1100, 1600, 1800)))
    assert odom.connected_capture_poses(history, None, history[0][0], history[-1][0]) is None


def test_byte_eviction_removes_delayed_registration(monkeypatch):
    card, clock = prepared(monkeypatch)
    card._depth_history.max_bytes = 1024
    for stamp in range(900, 1801, 100):
        velocity(card, clock, stamp)
    depth_input(card, 1000 * 10**6, 3000)
    detector_input(card, 1000 * 10**6)
    assert card._depth_history.bytes_used == 0
    latest = scene(card)
    assert latest["frame_id"] == 1800 and latest["map"][0, 0] == 3.
    # Eviction removes capture registration, while the latest decoded map may
    # still supply the baseline receipt estimate with its original age.
    estimate = latest["target_observation"]
    assert estimate.receipt_associated and estimate.capture_ms is None
    assert estimate.depth.get("capture_ms") is None and not estimate.registrations
    assert "compensation" not in latest and "compensation" not in estimate.depth
    assert estimate.metric_receipt_ms == estimate.visibility_receipt_ms == 1800
    clock[0] = 1900
    depth_input(card, 1000 * 10**6, 500)
    detector_input(card, 1000 * 10**6)
    assert scene(card)["target_observation"] is estimate
    assert estimate.metric_receipt_ms == 1800 and estimate.depth["map"][0, 0] == 3.
    clock[0] = 2300
    assert (scene(card) or {}).get("target_observation") is None


def test_fresh_depth_cannot_renew_a_silent_detector(monkeypatch):
    card, clock = prepared(monkeypatch)
    for stamp in range(900, 2301, 100):
        velocity(card, clock, stamp)
        if stamp >= 1800:
            depth_input(card, (stamp - 800) * 10**6, 3100)
        if stamp == 1800:
            detector_input(card, 1000 * 10**6)
            assert scene(card)["target_observation"].state_ms == 1800
    result = scene(card)
    assert result["compensation"].reference_ms == 2300
    assert result.get("target_observation") is None


def test_late_mount_correction_changes_registration_without_renewing_camera(monkeypatch):
    from test_navi_target_projection import _moving_camera
    card, clock, mount = _moving_camera(monkeypatch)
    card._config.state_evidence_schema = "motus.state_evidence/1"
    card._config.max_obs_age_ms = 500
    card._adopt_odom_interface(dict(schema="motus.odom/1", rate_hz=10, timing={"stamp_source": "robot"}))
    for stamp in range(1300, 2201, 100):
        velocity(card, clock, stamp)
    ns = 1400 * 10**6
    mount(1400, .1)
    depth_input(card, ns, 3000)
    detector_input(card, ns)
    before = scene(card)
    first = before["target_observation"]
    mount(1400, .2)
    after = scene(card)
    replacement = after["target_observation"]
    assert first.revision in card._superseded_pair_revisions and replacement.revision is not first.revision
    assert before["compensation"].revision != after["compensation"].revision
    assert after["compensation"].deadline_ms == before["compensation"].deadline_ms
    assert replacement.depth["frame_id"] == first.depth["frame_id"] == 2200


def test_pose_frame_restart_cannot_backdate_the_new_map(monkeypatch):
    card, clock = prepared(monkeypatch)
    for stamp in range(900, 1801, 100):
        clock[0] = stamp
        packet = dict(schema="motus.odom/1", stamp_ms=stamp, frame="body", twist=[.2, 0., None, None, None, 0.],
                      pose=dict(stamp_ms=stamp, frame_id="map-a" if stamp < 1400 else "map-b",
                                child_frame_id="body", position=[.0002 * stamp, 0., 0.],
                                quaternion=[0., 0., 0., 1.]))
        card._on_string("odom", SimpleNamespace(data=json.dumps(packet)))
    ns = 1000 * 10**6
    depth_input(card, ns, 3000)
    detector_input(card, ns)
    latest = scene(card)
    assert latest["frame_id"] == 1800 and "compensation" not in latest
    assert latest["pose_epoch_mismatch"] and latest.get("obstacle_capture_pose") is None
    assert latest["target_observation"].depth["pose_epoch_mismatch"]


def test_velocity_cannot_certify_conflicting_fixes_after_a_pose_dropout():
    timeline = odom.VelocityTimeline()
    for stamp in range(1000, 1801, 100):
        timeline = timeline.insert((stamp, stamp, (0., 0., 0.)), gap_ms=250)
    history = tuple((stamp * 10**6, odom.PlanarPose(stamp, ("map", "body"), x, 0., 0.))
                    for stamp, x in ((1000, 0.), (1800, 5.)))
    assert odom.connected_capture_poses(history, timeline, history[0][0], history[-1][0]) is None


def test_consistent_measured_speed_bridges_an_absolute_fix_dropout():
    timeline = odom.VelocityTimeline()
    for stamp in range(1000, 1801, 100):
        timeline = timeline.insert((stamp, stamp, (.2, 0., 0.)), gap_ms=250)
    history = tuple((stamp * 10**6, odom.PlanarPose(stamp, ("map", "body"), x, 0., 0.))
                    for stamp, x in ((1000, 1.), (1800, 1.16)))
    assert odom.connected_capture_poses(history, timeline, history[0][0], history[-1][0]) == (
        history[0][1], history[-1][1])


@pytest.mark.parametrize("consume_estimate", [False, True])
def test_delayed_asynchronous_fixed_camera_registers_actual_detector_rays(monkeypatch, consume_estimate):
    from plugins.navi import camera, local_path
    card, clock = prepared(monkeypatch)
    geometry = local_path.camera_square(camera.HorizontalIntrinsics(640, 400., 320.), (480, 400., 240.), .2)
    card._config.local_geometry = card._config.scan_geometry = geometry
    tracker = card._state.tracker
    def observe():
        objects, sample, motion, receipt = card._observation_snapshot(with_capture_timing=True)
        return tracker.step(detections=objects, depth=sample, target_observation=sample.get("target_observation"),
                            target="chair", config=card._config, ego=(.2, 0., 0.), dt=.1,
                            receipt_ms=receipt, odom=motion)
    for stamp in range(900, 2001, 100):
        velocity(card, clock, stamp)
        if stamp == 1800:
            detector_input(card, 1000 * 10**6)
        elif stamp == 1900:
            depth_input(card, 1100 * 10**6, 3000)
            if consume_estimate:
                track = observe()
                original = track.measured_point
                assert original.capture_ms is None and original.metric_receipt_ms == 1900
        elif stamp == 2000:
            detector_input(card, 1200 * 10**6)
    pair = scene(card).get("target_observation")
    assert pair is not None
    if consume_estimate:
        assert pair.receipt_associated and pair.capture_ms is None
        assert pair.revision is original.revision and pair.metric_receipt_ms == 1900
        assert observe() is track and track.measured_range_m is None
        assert track.measured_point.capture_ms is None and track.measured_point.metric_receipt_ms == 1900
        assert track.measured_point.state_deadline_ms <= 1900 + card._config.depth_age_limit_ms
    else:
        assert pair.capture_ms == 1000 and pair.depth_observation_ms == 1100
        assert pair.state_ms == 2000 and pair.registrations
        assert pair.sample_crops[0]["_sample_mask"] is not None


@pytest.mark.parametrize("blocked_stage", ["decode", "nearest_by_band"])
def test_first_callback_owns_delayed_pixels_and_receipt(monkeypatch, blocked_stage):
    import threading
    from concurrent.futures import ThreadPoolExecutor
    card, clock = prepared(monkeypatch)
    for stamp in range(900, 1801, 100):
        velocity(card, clock, stamp)
    entered, release = threading.Event(), threading.Event()
    original = getattr(depth, blocked_stage)
    def block_first(*args):
        if not entered.is_set():
            entered.set()
            assert release.wait(5)
        return original(*args)
    monkeypatch.setattr(depth, blocked_stage, block_first)
    ns = 1000 * 10**6
    with ThreadPoolExecutor(1) as pool:
        first = pool.submit(depth_input, card, ns, 700)
        try:
            assert entered.wait(5)
            velocity(card, clock, 1900)
            depth_input(card, ns, 3500)
        finally:
            release.set()
        first.result()
    detector_input(card, ns)
    result = scene(card)
    assert result["frame_id"] == result["target_observation"].depth["frame_id"] == 1800
    assert result["map"][0, 0] == pytest.approx(.7)
    assert result["compensation"].deadline_ms <= 1800 + card._config.depth_age_limit_ms


def run_sparse_fixes(card, clock, *, invalid_at=(), residual=0., yaw=0., all_poses=False):
    import math
    for stamp in range(900, 1801, 50):
        clock[0] = stamp + 9
        packet = dict(schema="motus.odom/1", stamp_ms=stamp, valid=stamp not in invalid_at,
                      frame="body", twist=[.2, 0., None, None, None, 0.])
        if all_poses or stamp in (900, 1500):
            angle = yaw if stamp >= 1500 else 0.
            packet["pose"] = dict(stamp_ms=stamp, frame_id="map", child_frame_id="body",
                                  position=[.0002 * (stamp - 900) + (residual if stamp >= 1500 else 0.), 0., 0.],
                                  quaternion=[0., 0., math.sin(angle/2), math.cos(angle/2)])
        card._on_string("odom", SimpleNamespace(data=json.dumps(packet)))
    ns = 1009 * 10**6
    depth_input(card, ns, 3000)
    detector_input(card, ns)
    return scene(card)


@pytest.mark.parametrize("invalid", [(1300,), (1800,), tuple(range(900, 1801, 50))])
def test_invalid_absolute_measurement_cannot_register_delayed_capture(monkeypatch, invalid):
    card, clock = prepared(monkeypatch)
    latest = run_sparse_fixes(card, clock, invalid_at=invalid, all_poses=True)
    assert latest["frame_id"] == 1809 and "compensation" not in latest
    assert "compensation" not in latest["target_observation"].depth
    if 1800 in invalid:
        assert all(card._odom[axis] is None for axis in ("vx", "vy", "wz"))


@pytest.mark.parametrize("residual,yaw", [(.001, 0.), (0., .002), (5., 0.)])
def test_sparse_absolute_disagreement_is_carried_to_swept_space(monkeypatch, residual, yaw):
    card, clock = prepared(monkeypatch)
    result = run_sparse_fixes(card, clock, residual=residual, yaw=yaw)
    assert result is not None
    for candidate in (result["compensation"], result["target_observation"].depth["compensation"]):
        assert candidate.shift_error + 1e-12 >= residual
        assert candidate.turn_error == pytest.approx(yaw)


def test_rebind_discards_old_inflight_owner_and_accepts_new_generation(monkeypatch):
    import threading
    from concurrent.futures import ThreadPoolExecutor
    card, clock = prepared(monkeypatch)
    entered, release = threading.Event(), threading.Event()
    original = depth.decode
    def block_first(data):
        if not entered.is_set():
            entered.set()
            assert release.wait(5)
        return original(data)
    monkeypatch.setattr(depth, "decode", block_first)
    ns = 1000 * 10**6
    with ThreadPoolExecutor(1) as pool:
        old = pool.submit(depth_input, card, ns, 700)
        try:
            assert entered.wait(5)
            with card._obs_lock:
                card._reset_pair_source(card._pair_source[1:])
            clock[0] = 1010
            depth_input(card, ns, 3500)
        finally:
            release.set()
        old.result()
    assert scene(card)["frame_id"] == 1010 and scene(card)["map"][0, 0] == pytest.approx(3.5)
    assert not card._depth_inflight


@pytest.mark.parametrize("broken_association", [False, True])
def test_fast_detector_corroborates_delayed_native_pixels(monkeypatch, broken_association):
    from plugins.navi import camera, local_path
    card, clock = prepared(monkeypatch)
    geometry = local_path.camera_square(camera.HorizontalIntrinsics(640, 400., 320.), (480, 400., 240.), .2)
    card._config.local_geometry = card._config.scan_geometry = geometry
    for stamp in range(900, 2601, 100):
        velocity(card, clock, stamp)
        if broken_association and stamp == 1600:
            card._on_string("objects", SimpleNamespace(data=json.dumps(
                dict(source_stamp_ns=(stamp - 100) * 10**6, source_frame_id="front_optical", objects=[]))))
        else:
            detector_input(card, (stamp - 100) * 10**6)
        if 1900 <= stamp <= 2100:
            capture = stamp - 800
            depth_input(card, capture * 10**6, 3000)
            pair = (scene(card) or {}).get("target_observation")
            if broken_association:
                assert pair is None
                return
            assert pair is not None and pair.state_ms == stamp
            assert pair.capture_ms == capture and pair.detector_receipt_ms == capture + 100
            assert pair.confirmed_by["source_stamp_ns"] == (stamp - 100) * 10**6
            assert pair.depth["frame_id"] == stamp
    assert (scene(card) or {}).get("target_observation") is None
    clock[0] += 1
    assert scene(card) is None


def test_first_detector_ingress_owns_target_across_concurrent_parsing(monkeypatch):
    import threading
    from concurrent.futures import ThreadPoolExecutor, TimeoutError
    card, clock = prepared(monkeypatch)
    for stamp in range(900, 1801, 100):
        velocity(card, clock, stamp)
    ns = 1000 * 10**6
    depth_input(card, ns, 3000)
    entered, parsed_repeat, release = threading.Event(), threading.Event(), threading.Event()
    original = json.loads
    def parse(data, *args, **kwargs):
        packet = original(data, *args, **kwargs)
        if packet.get("tag") == "first":
            entered.set()
            assert release.wait(5)
        elif packet.get("tag") == "repeat":
            parsed_repeat.set()
        return packet
    monkeypatch.setattr(json, "loads", parse)
    def publish(tag):
        payload = dict(tag=tag, source_stamp_ns=ns, source_frame_id="front_optical",
                       objects=[dict(name=tag, confidence=.99, position=[0., 0.])])
        card._on_string("objects", SimpleNamespace(data=json.dumps(payload)))
    with ThreadPoolExecutor(2) as pool:
        first = pool.submit(publish, "first")
        try:
            assert entered.wait(5)
            clock[0] = 1900
            repeat = pool.submit(publish, "repeat")
            assert parsed_repeat.wait(5)
            try:
                repeat.result(timeout=.1)
            except TimeoutError:
                pass  # The parsed repeat is awaiting the earlier detector callback.
        finally:
            release.set()
        first.result()
        repeat.result()
    pair = scene(card)["target_observation"]
    assert pair.detector_receipt_ms == 1800
    assert pair.detections["objects"][0]["name"] == "first"


def test_rebind_releases_old_detector_waiters_without_waiting_for_retired_parser(monkeypatch):
    import threading
    from concurrent.futures import ThreadPoolExecutor
    card, clock = prepared(monkeypatch)
    entered, parsed_old_repeat, release = threading.Event(), threading.Event(), threading.Event()
    original = json.loads
    def parse(data):
        packet = original(data)
        if packet["tag"] == "retired":
            entered.set()
            assert release.wait(5)
        elif packet["tag"] == "old repeat":
            parsed_old_repeat.set()
        return packet
    monkeypatch.setattr(json, "loads", parse)
    def publish(tag):
        packet = dict(tag=tag, source_stamp_ns=1000 * 10**6, source_frame_id="front_optical",
                      objects=[dict(name=tag, confidence=.99, position=[0., 0.])])
        card._on_string("objects", SimpleNamespace(data=json.dumps(packet)))
    with ThreadPoolExecutor(3) as pool:
        retired = pool.submit(publish, "retired")
        try:
            assert entered.wait(5)
            repeat = pool.submit(publish, "old repeat")
            assert parsed_old_repeat.wait(5)
            with card._obs_lock:
                card._reset_pair_source(card._pair_source[1:])
            clock[0] = 1010
            fresh = pool.submit(publish, "new")
            fresh.result(timeout=1)
            repeat.result(timeout=1)
            assert card._detector_high_ns == 1000 * 10**6
            assert card._objects["objects"][0]["name"] == "new"
        finally:
            release.set()
        retired.result()
    assert card._objects_ms == 1010 and card._objects["objects"][0]["name"] == "new"
