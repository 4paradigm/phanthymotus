"""Asynchronous registered inputs retain the actual depth pixels and capture geometry."""
import json
import math
from types import SimpleNamespace
import zlib

import numpy as np
import pytest

from plugins.navi import camera, local_path, odom, policy
from test_navi_timing import card_and_clock, depth_input, detector_input, scene


def _independent_camera(card):
    binding = dict(card._binding, depth_map="/front/hardware_depth")
    vendor = dict(card._depth_vendor)
    declarations = {topic: dict(schema="motus.camera/1", id="front", topic=topic, width=640, height=480,
        K=[400, 0, 320, 0, 400, 240, 0, 0, 1], D=[0.]*5, distortion_model="pinhole", vendor=vendor)
        for topic in binding.values()}
    card._binding = binding
    assert not card._adopt_camera(declarations, binding)
    return declarations


@pytest.mark.parametrize("registered", [False, True])
def test_fixed_asynchronous_inputs_use_the_same_crop_evidence_without_odometry(monkeypatch, registered):
    card, clock = card_and_clock(monkeypatch)
    if registered:
        _independent_camera(card)
    detector_input(card, 1000 * 10**6)
    clock[0] = 1055
    depth_input(card, 1050 * 10**6, 2500)
    estimate = scene(card)["target_observation"]
    assert estimate.receipt_associated and estimate.capture_ms is None
    assert estimate.depth.get("capture_ms") is None and not estimate.registrations
    assert estimate.metric_receipt_ms == 1055 and estimate.depth_observation_ms == 1055
    clock[0] = 1205
    detector_input(card, 1200 * 10**6)
    pair = scene(card).get("target_observation")
    assert pair is not None and pair.depth["source_stamp_ns"] == 1050 * 10**6
    assert not pair.receipt_associated and pair.metric_receipt_ms == 1055
    assert pair.capture_ms == 1000 and pair.depth_observation_ms == 1050
    assert pair.confirmed_by["source_stamp_ns"] == 1200 * 10**6
    assert pair.crop_for(pair.confirmed_by["objects"][0])["bbox_norm"] == pytest.approx([220/640, .25, 420/640, .75])


def _moving_camera(monkeypatch, *, missing=None, duplicate=False, near_inside=False,
                   world_target=None, body_motion=False, head_motion=True, distortion=None, near_person=False):
    card, clock = card_and_clock(monkeypatch)
    geometry = local_path.camera_square(camera.HorizontalIntrinsics(640, 400., 320.),
                                       (480, 400., 240.), .2)
    card._config.local_geometry = card._config.scan_geometry = geometry
    base = geometry.base_from_optical.copy()
    declaration = dict(schema="motus.camera_mount/1", mode="dynamic", length_unit="m",
        parent_frame="base_link", child_frame="front_optical", transform_direction="body_from_camera",
        topic="/front/mount", epoch="mount1", version="1", accuracy_validated=True)
    vendor = dict(card._depth_vendor, clock_id="camera1", body_mount=declaration)
    binding = dict(card._binding, body_mount=declaration["topic"])
    declarations = {topic: dict(schema="motus.camera/1", id="front", topic=topic, width=640, height=480,
        K=[400, 0, 320, 0, 400, 240, 0, 0, 1], D=[0.]*5 if distortion is None else distortion,
        distortion_model="plumb_bob" if distortion else "pinhole", vendor=vendor)
        for role, topic in binding.items() if role != "body_mount"}
    card._binding = binding
    assert not card._adopt_camera(declarations, binding)
    poses, matrices = {}, {}

    def optical_target(stamp):
        pose = poses[stamp]
        c, s = math.cos(pose.yaw), math.sin(pose.yaw)
        body = np.array([[c, -s, 0, pose.x], [s, c, 0, pose.y], [0, 0, 1, 0], [0, 0, 0, 1]])
        return np.linalg.solve(body @ matrices[stamp], (*world_target, 1.))[:3]

    def mount(stamp, angle):
        if not head_motion:
            angle = 0.
        c, s = math.cos(angle), math.sin(angle)
        rotation = np.eye(4)
        rotation[:3, :3] = [[c, -s, 0], [s, c, 0], [0, 0, 1]]
        matrix = base @ rotation
        if world_target is not None:
            fraction = (stamp - 1000) / 100
            matrix[:3, 3] = (.08 * fraction if head_motion else 0.,
                             .04 * fraction if head_motion else 0., .4)
        matrices[stamp] = matrix
        packet = dict(declaration, matrix=matrix.tolist(), stamp_ns=stamp*10**6, status="available",
                      stamp_source="measurement", clock_id="camera1")
        card._on_string("body_mount", SimpleNamespace(data=json.dumps(packet)))
        return matrix
    def detector(stamp):
        if world_target is not None:
            x, y, z = optical_target(stamp)
            u, v = 320 + 400*x/z, 240 + 400*y/z
            position, box = [2*u/640-1, 2*v/480-1], [(u-32)/640, (v-32)/480, (u+32)/640, (v+32)/480]
        else:
            position, box = [0., 0.], [.45, 208/480, .55, 272/480]
        obj = dict(name="person", confidence=.99, position=[0., 0.],
                   bbox_norm=box)
        obj["position"] = position
        objects = [obj, dict(obj)] if duplicate and stamp == 1200 else [obj]
        card._on_string("objects", SimpleNamespace(data=json.dumps(dict(source_stamp_ns=stamp*10**6,
            source_frame_id="front_optical", timestamp=stamp/1000, objects=objects))))
    for stamp, angle in ((1000, math.pi/4), (1100, 0.), (1200, math.pi/4)):
        clock[0] = stamp + 5
        fraction = (stamp - 1000) / 100 if body_motion else 0.
        poses[stamp] = odom.PlanarPose(stamp, ("odom", "base_link"), .2*fraction, -.1*fraction, .15*fraction)
        if missing != ("pose", stamp):
            card._obstacle_poses.append((stamp*10**6, poses[stamp]))
        if missing != ("mount", stamp):
            mount(stamp, angle)
        if stamp == 1100:
            millimetres = 3000 if world_target is None else round(optical_target(stamp)[2] * 1000)
            pixels = np.full((480, 640), millimetres, dtype="<u2")
            # This coherent near patch is inside the native bounding rectangle,
            # but outside the detector's actual rotated crop.
            if world_target is None:
                pixels[199:215, 345:361] = 600
            if near_inside:
                pixels[236:245, 316:325] = 600
            if near_person:
                pixels[193:288, 273:368] = 600
            header = SimpleNamespace(stamp=SimpleNamespace(sec=1, nanosec=100_000_000), frame_id="front_optical")
            card._on_depth_map(SimpleNamespace(header=header, data=zlib.compress(pixels.tobytes())))
        else:
            detector(stamp)
    return card, clock, mount


def test_dynamic_mount_projects_owned_pixels_without_sampling_the_rectangular_surround(monkeypatch):
    card, clock, _ = _moving_camera(monkeypatch)
    pair = scene(card).get("target_observation")
    assert pair is not None
    crop = pair.crop_for(pair.confirmed_by["objects"][0])
    sample, config = policy.paired_inputs(pair, card._config, clock[0])
    measurement = policy._target_measurement(crop, sample, config, person=True)
    assert measurement.range_m == pytest.approx(3.)
    assert np.linalg.norm(measurement.surface) == pytest.approx(3.)
    unmasked = dict(crop)
    unmasked.pop("_sample_mask")
    assert np.linalg.norm(policy._target_measurement(unmasked, sample, config, person=True).surface) < 1.
    assert pair.depth["map"][205, 350] == pytest.approx(.6)
    assert pair.detections["source_stamp_ns"] == 1000 * 10**6
    assert pair.depth["source_stamp_ns"] == 1100 * 10**6 and pair.observation_ms == 1105 and pair.capture_ms == 1000
    clock[0] = 1605
    assert (scene(card) or {}).get("target_observation") is None


def test_dynamic_mount_retains_the_measured_close_person_surface(monkeypatch):
    card, clock, _ = _moving_camera(monkeypatch, near_inside=True)
    pair = scene(card).get("target_observation")
    assert pair is not None
    sample, config = policy.paired_inputs(pair, card._config, clock[0])
    crop = pair.crop_for(pair.confirmed_by["objects"][0])
    assert np.linalg.norm(policy._target_measurement(crop, sample, config, person=True).surface) < .61


@pytest.mark.parametrize("missing", [("mount", 1000), ("mount", 1100), ("mount", 1200), ("pose", 1000)])
def test_dynamic_pair_does_not_guess_missing_capture_transforms(monkeypatch, missing):
    card, _, _ = _moving_camera(monkeypatch, missing=missing)
    assert scene(card).get("target_observation") is None


def test_dynamic_pair_rejects_ambiguous_crossing_detections(monkeypatch):
    card, _, _ = _moving_camera(monkeypatch, duplicate=True)
    assert scene(card).get("target_observation") is None


def test_corrected_detector_mount_retires_the_projected_crop(monkeypatch):
    card, _, mount = _moving_camera(monkeypatch)
    old = scene(card).get("target_observation")
    assert old is not None
    mount(1000, math.pi/4 + .01)
    assert old.revision in card._superseded_pair_revisions
    pair = scene(card).get("target_observation")
    assert pair is not None and pair.revision is not old.revision
    assert pair.observation_ms == old.observation_ms


@pytest.mark.parametrize("stamp", [1000, 1100, 1200])
def test_late_capture_mount_completes_the_original_asynchronous_range(monkeypatch, stamp):
    card, clock, mount = _moving_camera(monkeypatch, missing=("mount", stamp))
    assert scene(card).get("target_observation") is None
    clock[0] = 1260
    mount(stamp, 0. if stamp == 1100 else math.pi/4)
    pair = scene(card).get("target_observation")
    assert pair is not None and pair.observation_ms == 1105 and pair.capture_ms == 1000
    assert pair.depth["source_stamp_ns"] == 1100 * 10**6
    assert pair.depth["frame_id"] == 1105


@pytest.mark.parametrize("body_motion,head_motion", [(False, False), (True, False), (False, True), (True, True)])
def test_dynamic_metric_point_stays_at_its_world_location(monkeypatch, body_motion, head_motion):
    from plugins.navi.track import ObservationFrame
    goal = (3.2, .5, .6)
    card, clock, _ = _moving_camera(monkeypatch, world_target=goal,
                                   body_motion=body_motion, head_motion=head_motion)
    pair = scene(card).get("target_observation")
    assert pair is not None
    sample, config = policy.paired_inputs(pair, card._config, clock[0])
    measurement = policy._target_measurement(pair.crop_for(pair.confirmed_by["objects"][0]), sample, config)
    frame = ObservationFrame.from_geometry(config.scan_geometry)
    body_point = np.asarray(frame.axes) @ measurement.point + frame.origin
    pose = sample["obstacle_capture_pose"]
    c, s = math.cos(pose.yaw), math.sin(pose.yaw)
    world = np.array([[c, -s], [s, c]]) @ body_point + (pose.x, pose.y)
    assert tuple(world) == pytest.approx(goal[:2], abs=.015)
    assert pair.capture_ms == 1000 and pair.depth_observation_ms == pose.stamp_ms == 1100


def test_dynamic_reprojection_does_not_guess_a_nonlinear_lens_warp(monkeypatch):
    card, _, _ = _moving_camera(monkeypatch, distortion=[.1, -.02, .001, 0., 0.])
    assert scene(card).get("target_observation") is None


@pytest.mark.parametrize("scheduled", [False, True])
@pytest.mark.parametrize("scene_kind", ["normal", "small_foreground", "near_person"])
def test_dynamic_async_range_reaches_the_wire(monkeypatch, scheduled, scene_kind):
    from plugins.navi import plugin
    card, clock, _ = _moving_camera(monkeypatch, near_inside=scene_kind == "small_foreground",
                                   near_person=scene_kind == "near_person")
    monkeypatch.setattr(plugin.time, "monotonic", lambda: clock[0] / 1000)
    card._running = True
    card._command_timer = object() if scheduled else None
    card._ttl_ms = 300
    card._descriptor = {"rate": {"max_obs_age_ms": 500, "watchdog_ms": 300}}
    card._config.local_planning = True
    card._config.local_controller = "dwa"
    card._state = policy.State(target="person")
    packets = []
    card._publisher = SimpleNamespace(publish=lambda packet: packets.append(json.loads(packet.data)))
    card._on_string("odom", SimpleNamespace(data=json.dumps(dict(schema="motus.odom/1",
        stamp_ms=1205, frame="body", twist=[0., 0., 0., 0., 0., 0.]))))
    card._tick()
    if scene_kind == "small_foreground":
        fix = card._state.tracker.track.measured_point
        assert card._last_decision.distance_m == pytest.approx(3.)
        assert np.linalg.norm(fix.standoff_point) == pytest.approx(.6)
        assert card._last_decision.status == policy.AVOIDING
        assert card._last_decision.values == [0.] * 6
        assert not any(any(packet["values"]) for packet in packets)
        return
    if scene_kind == "near_person":
        assert card._last_decision.distance_m < .61
        assert card._last_decision.status == policy.AVOIDING
        assert "停车圆环内侧" in card._last_decision.reason
        assert not any(any(packet["values"]) for packet in packets)
        return
    first, = packets
    assert first["values"][0] > 0.
    assert first["obs_stamp_ms"] == 1105
    assert first["stamp_ms"] + first["ttl_ms"] <= 1605


def test_projected_crop_keeps_disappeared_identities_in_the_ambiguity_check():
    from plugins.navi.track import corroborated_crops, reprojected_crops
    def frame(*boxes):
        return dict(source_frame_id="front_optical", objects=[dict(name="person", confidence=.99,
            position=[0., 0.], bbox_norm=box) for box in boxes])
    first = frame([.3, .4, .5, .6], [.4, .4, .6, .6])
    second = frame([.3, .4, .5, .6])
    third = frame([.35, .4, .55, .6])
    image = np.full((480, 640), 3.)
    expected = corroborated_crops(first, (second, third), image.shape, .15)
    indices, _ = reprojected_crops(first, (second, third), image, (400., 320., 400., 240.),
                                   [np.eye(4)]*3, .15, (640, 480))
    assert indices == expected == (None,)


def test_late_projection_correction_cannot_rebuild_an_expired_detector_bracket(monkeypatch):
    card, clock, mount = _moving_camera(monkeypatch)
    old = scene(card)["target_observation"]
    clock[0] = 1305
    card._obstacle_poses.append((1300 * 10**6, odom.PlanarPose(1300, ("odom", "base_link"), 0., 0., 0.)))
    mount(1300, math.pi/4)
    obj = dict(name="person", confidence=.99, position=[0., 0.], bbox_norm=[.45, 208/480, .55, 272/480])
    card._on_string("objects", SimpleNamespace(data=json.dumps(dict(source_stamp_ns=1300*10**6,
        source_frame_id="front_optical", objects=[obj]))))
    assert scene(card)["target_observation"].revision is old.revision
    clock[0] = 1605
    assert (scene(card) or {}).get("target_observation") is None
    clock[0] = 3505
    scene(card)
    assert 1000 * 10**6 not in card._pending_detections
    mount(1000, math.pi/4 + .01)
    assert old.revision in card._superseded_pair_revisions
    assert (scene(card) or {}).get("target_observation") is None


def test_fast_mount_feedback_keeps_live_registration_and_still_retires_corrections(monkeypatch):
    card, clock, mount = _moving_camera(monkeypatch)
    original = scene(card)["target_observation"]
    for stamp in range(1208, 1473, 8):
        clock[0] = stamp
        mount(stamp, math.pi/4)
    assert clock[0] - original.capture_ms == 472
    assert clock[0] - original.observation_ms == 367
    assert len(card._mounts) > 32
    assert scene(card)["target_observation"].revision is original.revision
    mount(1000, math.pi/4 + .01)
    assert original.revision in card._superseded_pair_revisions
    corrected = scene(card)["target_observation"]
    assert corrected.revision is not original.revision and corrected.observation_ms == original.observation_ms == 1105
    clock[0] = 1510
    mount(1510, math.pi/4)
    assert 1000 * 10**6 in card._mounts
    clock[0] = 3510
    mount(3510, math.pi/4)
    assert 1000 * 10**6 not in card._mounts
    assert (scene(card) or {}).get("target_observation") is None


@pytest.mark.parametrize("distortion", [0., 1., "invalid", [float("nan")], [float("inf")], ["invalid"], [True]])
def test_malformed_distortion_cannot_crash_or_enable_dynamic_projection(monkeypatch, distortion):
    card, _, _ = _moving_camera(monkeypatch, distortion=distortion)
    assert scene(card).get("target_observation") is None


@pytest.mark.parametrize("late_mount", [False, True])
def test_unstamped_detector_uses_depth_mount_for_receipt_range_without_odom(monkeypatch, late_mount):
    card, clock, mount = _moving_camera(monkeypatch, head_motion=False)
    card._obstacle_poses.clear()
    clock[0] = 1305
    ns = 1300 * 10**6
    if not late_mount:
        mount(1300, 0.)
    obj = dict(name="chair", confidence=.99, position=[0., 0.], bbox_norm=[.4, .4, .6, .6])
    def detector(publication):
        card._on_string("objects", SimpleNamespace(data=json.dumps(dict(timestamp=publication, objects=[obj]))))
    clock[0] = 1300
    detector(1.300)
    clock[0] = 1305
    depth_input(card, ns, 2300)
    clock[0] = 1310
    detector(1.300)
    assert policy.paired_inputs(scene(card)["target_observation"], card._config, clock[0])[0] is None
    detector(1.310)
    if late_mount:
        pair = scene(card)["target_observation"]
        assert policy.paired_inputs(pair, card._config, clock[0])[0] is None
        clock[0] += 20
        mount(1300, 0.)
    pair = scene(card)["target_observation"]
    sample, config = policy.paired_inputs(pair, card._config, clock[0])
    assert sample is not None and sample["source_stamp_ns"] == ns
    assert pair.receipt_associated and pair.capture_ms is None and pair.metric_receipt_ms == 1305
    assert pair.depth_observation_ms == 1300 and pair.state_deadline_ms(500) == 1800
    assert sample.get("obstacle_capture_pose") is None
    crop = pair.crop_for(pair.confirmed_by["objects"][0])
    assert policy.target_distance(crop, sample, config) == pytest.approx(2.3, abs=.01)
    assert policy.paired_inputs(pair, config, 1305 + card._config.max_obs_age_ms)[0] is None
    # A correction for those pixels invalidates an outstanding checked command.
    packet = dict(card._depth_vendor["body_mount"], status="unavailable", stamp_ns=ns)
    card._on_string("body_mount", SimpleNamespace(data=json.dumps(packet)))
    assert pair.revision in card._superseded_pair_revisions
    assert policy.paired_inputs(scene(card).get("target_observation"), config, clock[0])[0] is None


@pytest.mark.parametrize("correction", [False, True], ids=["out-and-back", "late-intermediate-mount"])
def test_moving_head_cannot_range_a_legacy_detection_on_the_background(monkeypatch, correction):
    card, clock, mount = _moving_camera(monkeypatch, head_motion=True)
    # Isolate head motion with a stationary body throughout both exposures.
    card._published_commands.record(1300, (0., 0., 0.), 1600)
    obj = dict(name="chair", confidence=.99, position=[0., 0.], bbox_norm=[.4, .4, .6, .6])
    def detector():
        card._on_string("objects", SimpleNamespace(data=json.dumps(dict(timestamp=clock[0]/1000, objects=[obj]))))
    clock[0] = 1305
    mount(1300, 0.)
    detector()
    clock[0] = 1405
    mount(1400, 0. if correction else .45)
    depth_input(card, 1400 * 10**6, 4000)
    assert policy.paired_inputs(scene(card)["target_observation"], card._config, clock[0])[0] is None
    clock[0] = 1505
    mount(1500, 0.)
    detector()
    pair = scene(card)["target_observation"]
    if correction:
        assert policy.paired_inputs(pair, card._config, clock[0])[0] is not None
        mount(1375, .45)
        assert pair.revision in card._superseded_pair_revisions
    assert policy.paired_inputs(scene(card).get("target_observation"), card._config, clock[0])[0] is None


@pytest.mark.parametrize("unmapped,future_ms", [(True, 0), (False, 1)])
def test_legacy_mount_bracket_needs_mapped_capture_no_later_than_depth_receipt(monkeypatch, unmapped, future_ms):
    card, clock, mount = _moving_camera(monkeypatch, head_motion=False)
    if unmapped:
        card._depth_vendor = dict(card._depth_vendor, timestamp_source="driver_receive")
    obj = dict(name="chair", confidence=.99, position=[0., 0.], bbox_norm=[.4, .4, .6, .6])
    clock[0] = 1305
    mount(1300, 0.)
    card._on_string("objects", SimpleNamespace(data=json.dumps(dict(timestamp=1.305, objects=[obj]))))
    source_ms = 1305 + future_ms
    mount(source_ms, 0.)
    depth_input(card, source_ms * 10**6, 2300)
    clock[0] = 1310
    card._on_string("objects", SimpleNamespace(data=json.dumps(dict(timestamp=1.310, objects=[obj]))))
    assert policy.paired_inputs(scene(card).get("target_observation"), card._config, clock[0])[0] is None

@pytest.mark.parametrize("first,receipt", [(2000, 2010), (1290, 1810), (1306, 1310)])
def test_legacy_mount_bracket_limits_native_pixels_and_first_detection(monkeypatch, first, receipt):
    card, clock, mount = _moving_camera(monkeypatch, head_motion=False)
    card._obstacle_poses.clear()
    obj = dict(name="chair", confidence=.99, position=[0., 0.], bbox_norm=[.4, .4, .6, .6])
    clock[0] = first
    mount(1300, 0.)
    card._on_string("objects", SimpleNamespace(data=json.dumps(dict(timestamp=first/1000, objects=[obj]))))
    clock[0] = receipt
    depth_input(card, 1300 * 10**6, 4000)
    clock[0] += 10
    card._on_string("objects", SimpleNamespace(data=json.dumps(dict(timestamp=clock[0]/1000, objects=[obj]))))
    assert policy.paired_inputs(scene(card).get("target_observation"), card._config, clock[0])[0] is None


@pytest.mark.parametrize("source, yaw, half_width, usable", [
    ("absolute", .12, 12, False), ("absolute", .01, 12, True),
    ("absolute", .12, 80, True), ("published", .12, 12, False),
    ("published", .01, 12, True), ("velocity", .12, 12, False),
    ("velocity", .01, 40, True), ("uncovered", 0., 12, False)])
def test_receipt_range_requires_body_motion_to_fit_the_actual_crop(monkeypatch, source, yaw, half_width, usable):
    card, clock, mount = _moving_camera(monkeypatch, head_motion=False)
    card._obstacle_poses.clear()
    obj = dict(name="chair", confidence=.99, position=[0., 0.],
               bbox_norm=[.5-half_width/640, .3, .5+half_width/640, .7])

    def observe(stamp, angle):
        clock[0] = stamp
        mount(stamp, 0.)
        if source == "absolute":
            pose = odom.PlanarPose(stamp, ("odom", "base_link"), 0., 0., angle)
            card._obstacle_poses.append((stamp*10**6, pose))

    def detect():
        card._on_string("objects", SimpleNamespace(data=json.dumps(dict(timestamp=clock[0]/1000, objects=[obj]))))

    observe(1400, 0.)
    detect()
    if source == "published":
        card._published_commands.record(1400, (0., 0., yaw/.15), 1700)
    if source == "velocity":
        card._velocity_history.extend((ms, ms, (0., 0., yaw/.15 if ms <= 1550 else -yaw/.15))
                                      for ms in range(1400, 1701, 50))
    observe(1550, yaw)
    pixels = np.full((480, 640), 4., dtype=np.float32)
    center = round(320 + 400*math.tan(yaw))
    pixels[140:340, center-half_width:center+half_width+1] = 1.3*math.cos(yaw)
    card._set_depth_map(pixels, source_stamp_ns=1550*10**6, source_frame="front_optical")
    observe(1700, 0.)
    detect()
    pair = scene(card)["target_observation"]
    sample, config = policy.paired_inputs(pair, card._config, clock[0])
    assert (sample is not None) == usable
    if usable:
        assert policy.target_distance(pair.crop_for(pair.confirmed_by["objects"][0]), sample, config) == pytest.approx(
            1.3, abs=.03)


@pytest.mark.parametrize("interrupted", [False, True])
def test_late_native_depth_uses_detections_already_received_around_exposure(monkeypatch, interrupted):
    card, clock, mount = _moving_camera(monkeypatch, head_motion=False)
    card._obstacle_poses.clear()
    card._published_commands.record(1300, (0., 0., 0.), 1600)
    obj = dict(name="chair", confidence=.99, position=[0., 0.], bbox_norm=[.4, .4, .6, .6])
    for stamp in (1300, 1350, 1400, 1450):
        clock[0] = stamp
        mount(stamp, 0.)
        if stamp != 1350:
            detections = [] if interrupted and stamp == 1400 else [obj]
            card._on_string("objects", SimpleNamespace(data=json.dumps(dict(timestamp=stamp/1000, objects=detections))))
    clock[0] = 1500
    depth_input(card, 1350 * 10**6, 2300)
    pair = scene(card).get("target_observation")
    sample, config = policy.paired_inputs(pair, card._config, clock[0])
    if interrupted:
        assert sample is None
    else:
        assert sample is not None and pair.detector_receipt_ms == 1300 and pair.visibility_receipt_ms == 1450
        assert pair.metric_receipt_ms == 1500 and pair.depth_observation_ms == 1350
        assert policy.target_distance(pair.crop_for(pair.confirmed_by["objects"][0]), sample, config) == pytest.approx(2.3, abs=.01)


def test_late_body_pose_correction_retires_a_receipt_range(monkeypatch):
    card, clock, mount = _moving_camera(monkeypatch, head_motion=False)
    times = (1400, 1550, 1700)
    obj = dict(name="chair", confidence=.99, position=[0., 0.], bbox_norm=[.48, .4, .52, .6])
    for stamp in times:
        clock[0] = stamp
        mount(stamp, 0.)
        card._obstacle_poses.append((stamp*10**6, odom.PlanarPose(stamp, ("odom", "base_link"), 0., 0., 0.)))
        if stamp == 1550:
            depth_input(card, stamp*10**6, 4000)
        else:
            card._on_string("objects", SimpleNamespace(data=json.dumps(dict(timestamp=stamp/1000, objects=[obj]))))
    pair = scene(card)["target_observation"]
    assert policy.paired_inputs(pair, card._config, clock[0])[0] is not None
    card._obstacle_poses[-2] = (1550*10**6, odom.PlanarPose(1550, ("odom", "base_link"), 0., 0., .12))
    card._retire_changed_target_captures()
    card._refresh_paired_surface()
    assert pair.revision in card._superseded_pair_revisions
    assert policy.paired_inputs(scene(card).get("target_observation"), card._config, clock[0])[0] is None
