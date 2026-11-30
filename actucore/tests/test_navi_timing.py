"""Source-exposure association at the Navi callback boundary."""
import json
import zlib
from types import SimpleNamespace

import numpy as np
import pytest

from plugins.navi import plugin


def card_and_clock(monkeypatch, *, mapped=True, depth_topic="/front/jpeg/visual_depth"):
    card = plugin.NaviPlugin({}, executor=None)
    clock = [1005]
    monkeypatch.setattr(plugin.time, "time", lambda: (clock[0] + .01) / 1000)
    monkeypatch.setattr(plugin.time, "monotonic", lambda: (clock[0] + .01) / 1000)
    binding = {"objects": "/front/jpeg/objects", "depth_map": depth_topic}
    vendor = {"frame_id": "front_optical"}
    if mapped:
        vendor.update(timestamp_semantics="source_capture_mapped", clock_reference={
            "clock_id": "host_realtime", "timestamp_basis": "host_realtime", "domain_id": "boot1"})
    declarations = {topic: dict(schema="motus.camera/1", id="front", topic=topic, width=640,
                                height=480, half_fov_rad=.6, vendor=vendor,
                                pipeline=["camera", stage]) for topic, stage in
                    ((binding["objects"], "perception/vop"), (depth_topic, "perception/visual_depth"))}
    card._binding = binding
    assert card._adopt_camera(declarations, binding) == ""
    return card, clock


def depth_input(card, ns, mm):
    sec, nanosec = divmod(ns, 10**9)
    card._on_depth_map(SimpleNamespace(
        header=SimpleNamespace(stamp=SimpleNamespace(sec=sec, nanosec=nanosec), frame_id="front_optical"),
        data=zlib.compress(np.full((480, 640), mm, dtype="<u2").tobytes())))


def detector_input(card, ns, publication=1.12):
    payload = {"timestamp": publication, "source_stamp_ns": ns, "source_frame_id": "front_optical",
               "objects": [{"name": "chair", "confidence": .99, "position": [0, 0], "bbox": [220, 120, 420, 360]}]}
    card._on_string("objects", SimpleNamespace(data=json.dumps(payload)))


def scene(card):
    return card._observation_snapshot(with_capture_timing=True)[1]


@pytest.mark.parametrize("detector_first", [True, False])
def test_delayed_target_uses_a_and_latest_obstacle_uses_b(monkeypatch, detector_first):
    card, clock = card_and_clock(monkeypatch)
    a, b = 1000000001, 1100000002
    if detector_first:
        detector_input(card, a)
    depth_input(card, a, 3100)
    clock[0] = 1105
    depth_input(card, b, 800)
    if not detector_first:
        detector_input(card, a)
    result = scene(card)
    assert result.get("target_observation") is not None
    pair = result["target_observation"]
    assert pair.capture_ms == 1000
    assert pair.depth["source_stamp_ns"] == a
    assert pair.depth["map"][240, 320] == pytest.approx(3.1)
    assert result["map"][240, 320] == pytest.approx(.8)
    assert result["source_frame_id"] == "front_optical"
    clock[0] = 1150
    depth_input(card, a, 250)
    detector_input(card, a, publication=1.15)
    replay = scene(card)
    assert replay["frame_id"] == 1105 and replay["source_stamp_ns"] == b
    assert replay["target_observation"] is pair
    assert pair.depth["frame_id"] == 1005


def test_late_depth_can_join_a_pending_detector_within_the_same_millisecond(monkeypatch):
    card, clock = card_and_clock(monkeypatch)
    detector_input(card, 1000000001)
    depth_input(card, 1000000002, 400)
    estimate = scene(card)["target_observation"]
    assert estimate.receipt_associated and estimate.capture_ms is None
    assert estimate.depth["source_stamp_ns"] == 1000000002
    assert scene(card)["map"][240, 320] == pytest.approx(.4)
    card._running = True
    card._publisher = SimpleNamespace(publish=lambda _: None)
    card._dispatch_command()
    depth_input(card, 1000000001, 3500)
    result = scene(card)
    assert result["map"][240, 320] == pytest.approx(.4)
    assert result["target_observation"].depth["map"][240, 320] == pytest.approx(3.5)


def test_legacy_hardware_range_stays_receipt_timed_without_calibrated_registration(monkeypatch):
    card, _ = card_and_clock(monkeypatch, depth_topic="/another/depth")
    depth_input(card, 1000000000, 2000)
    detector_input(card, 1000000000)
    pair = scene(card).get("target_observation")
    assert pair is not None and pair.capture_ms is None
    assert pair.metric_receipt_ms == 1005
    assert card._list_visible_objects()["objects"][0]["distance_m"] == pytest.approx(2.)
    card, _ = card_and_clock(monkeypatch, mapped=False)
    depth_input(card, 1000000000, 2000)
    detector_input(card, 1000000000)
    pair = scene(card).get("target_observation")
    assert pair is not None and pair.capture_ms is None


def test_bounded_immutable_source_history():
    from plugins.navi import timing
    from plugins.navi.track import TargetObservation
    history = timing.DepthHistory(retain_ms=2, max_frames=2)
    key = ("front", 2)
    image = np.ones((2, 3))
    for stamp in (1000001, 1000002, 1000003):
        history.add(dict(source_key=key, source_stamp_ns=stamp, map=image))
    depth = history.match(key, 1000002, max_delta_ns=0)
    assert depth is history.match(key, 1000002, max_delta_ns=0)
    detections = {"objects": [{"position": [.2, -.3]}]}
    pair = TargetObservation(detections, depth, 1, key)
    image[:] = 8
    detections["objects"][0]["position"][0] = 1.
    assert pair.depth["map"][0, 0] == 1.
    assert pair.detections["objects"][0]["position"][0] == .2
    with pytest.raises(ValueError):
        pair.depth["map"].setflags(write=True)
    with pytest.raises(TypeError):
        pair.detections["objects"][0]["position"][0] = 4
    assert history.match(key, 1000001, max_delta_ns=0) is None
    assert history.match(("other", 2), 1000002, max_delta_ns=0) is None
    assert history.match(key, 1000004, max_delta_ns=1)["source_stamp_ns"] == 1000003
    history.add(dict(source_key=key, source_stamp_ns=5000000, map=image))
    assert history.match(key, 1000003, max_delta_ns=0) is None
    history.clear()
    assert history.match(key, 5000000, max_delta_ns=0) is None


def test_receipt_estimate_then_late_exact_pair_corrects_once_at_original_age(monkeypatch):
    from plugins.navi.track import Tracker
    card, clock = card_and_clock(monkeypatch)
    a = 1000000000
    detector_input(card, a)
    clock[0] = 1105
    depth_input(card, 1100000000, 500)
    tracker = Tracker()
    def observe():
        objects, depth, _, receipt = card._observation_snapshot(with_capture_timing=True)
        return tracker.step(detections=objects, depth=depth, target_observation=depth.get("target_observation"),
                            target="chair", config=card._config, ego=(0., 0., 0.), dt=.01, receipt_ms=receipt)
    track = observe()
    assert track is not None and track.hits == 1 and track.range_known
    assert track.measured_range_m == pytest.approx(.5)
    assert track.measured_point.capture_ms is None
    depth_input(card, a, 3200)
    assert observe() is track
    assert track.hits == 1 and track.measured_point.observation_ms == 1005
    assert track.measured_range_m == pytest.approx(3.2)
    assert track.range_m == pytest.approx(3.2)
    assert np.allclose(track.mean[2:], 0.)
    assert track.since_obs_s == pytest.approx(.100)
    clock[0] = 1150
    detector_input(card, a, publication=1.15)
    assert observe().measured_range_m is None and track.hits == 1
    detector_input(card, 1100000000, publication=1.15)
    assert observe().measured_range_m is None
    assert track.measured_point.capture_ms == 1000


def test_paired_completion_changes_wire_revision_without_changing_latest_scene(monkeypatch):
    card, clock = card_and_clock(monkeypatch)
    ns = 1000000001
    detector_input(card, ns)
    clock[0] = 1120
    depth_input(card, 1100000000, 600)
    before = card._observation_snapshot(with_capture_timing=True)
    depth_input(card, ns, 3000)
    after = card._observation_snapshot(with_capture_timing=True)
    assert before[0] is after[0] and before[1]["map"] is after[1]["map"] and before[3] == after[3]
    assert plugin._motion_inputs(*before[:3]) != plugin._motion_inputs(*after[:3])


def test_inventory_uses_paired_distance_not_latest_obstacle(monkeypatch):
    card, clock = card_and_clock(monkeypatch)
    depth_input(card, 1000000000, 3200)
    clock[0] = 1110
    depth_input(card, 1100000000, 800)
    detector_input(card, 1000000000)
    assert card._list_visible_objects()["objects"][0]["distance_m"] == pytest.approx(3.2, abs=.02)
    # The newer obstacle exposure is not bracketed yet. A matching detector
    # can still refer to the original completed range, without renewing it.
    detector_input(card, 1050000000)
    assert scene(card)["target_observation"].depth["source_stamp_ns"] == 1000000000
    assert card._list_visible_objects()["objects"][0]["distance_m"] == pytest.approx(3.2, abs=.02)
    clock[0] = 1505
    assert card._list_visible_objects()["objects"][0]["distance_m"] is None


def test_new_visual_without_depth_does_not_renew_metric_range(monkeypatch):
    from plugins.navi.track import Tracker
    card, clock = card_and_clock(monkeypatch)
    card._config.max_obs_age_ms = 200
    tracker = Tracker()
    depth_input(card, 1000000000, 3200)
    detector_input(card, 1000000000)
    def update():
        objects, depth, _, receipt = card._observation_snapshot(with_capture_timing=True)
        return tracker.step(detections=objects, depth=depth, target_observation=depth.get("target_observation"),
                            target="chair", config=card._config, ego=(0., 0., 0.), dt=.1, receipt_ms=receipt)
    track = update()
    assert track.navigation_range_known
    for stamp in (1150, 1250):
        clock[0] = stamp
        depth_input(card, stamp*10**6+1, 450)
        detector_input(card, stamp*10**6)
        assert update() is track and track.measured_range_m is None
    assert not track.navigation_range_known
    assert track.measured_point.observation_ms == 1005


def test_late_pose_revises_historical_pair_at_its_own_capture(monkeypatch):
    from plugins.navi.odom import PlanarPose
    card, clock = card_and_clock(monkeypatch)
    ns = 1000000000
    depth_input(card, ns, 3100)
    detector_input(card, ns)
    old = scene(card)["target_observation"]
    clock[0] = 1105
    depth_input(card, 1100000000, 700)
    card._obstacle_poses.extend([(ns, PlanarPose(1000, ("odom",), .04, 0., 0.)),
                                 (1100000000, PlanarPose(1100, ("odom",), .20, 0., 0.))])
    # The same refresh is triggered by the regular odom and mount callbacks.
    card._refresh_paired_surface()
    result = scene(card)
    fresh = result["target_observation"]
    assert fresh is not old and np.shares_memory(fresh.depth["map"], old.depth["map"])
    assert fresh.depth["obstacle_capture_pose"].x == .04
    assert old.depth["obstacle_capture_pose"] is None and result["source_stamp_ns"] == 1100000000
    assert fresh.capture_ms == old.capture_ms == 1000
    assert fresh.depth["frame_id"] == old.depth["frame_id"] == 1005


def test_pair_diagnostic_records_both_receipts_and_original_inference(monkeypatch):
    card, clock = card_and_clock(monkeypatch)
    depth_input(card, 1000000001, 3100)
    clock[0] = 1130
    detector_input(card, 1000000001, publication=1.12)
    rows = card._info().get("target_pairing", {}).get("samples")
    assert rows and rows[-1]["source_stamp_ns"] == 1000000001
    assert rows[-1]["depth_receipt_ms"] == 1005 and rows[-1]["detector_receipt_ms"] == 1130
    assert rows[-1]["detector_publication_s"] == 1.12 and rows[-1]["capture_ms"] == 1000


def test_binding_clock_epoch_discards_pending_and_completed_pairs(monkeypatch):
    card, _ = card_and_clock(monkeypatch)
    depth_input(card, 1000000001, 2200)
    detector_input(card, 1000000001)
    original = scene(card)["target_observation"]
    detector_input(card, 1001000000)
    binding = card._binding
    vendor = dict(card._depth_vendor, clock_reference=dict(card._depth_vendor["clock_reference"], domain_id="boot2"))
    declarations = {topic: dict(schema="motus.camera/1", id="front", topic=topic, width=640, height=480,
                                vendor=vendor) for topic in binding.values()}
    card._adopt_camera(declarations, binding)
    depth_input(card, 1001000000, 1800)
    assert scene(card).get("target_observation") is None
    detector_input(card, 1001000000)
    assert scene(card)["target_observation"].source_key != original.source_key


def test_tracker_retains_capture_point_and_transports_delayed_range(monkeypatch):
    from plugins.navi import policy
    card, clock = card_and_clock(monkeypatch)
    state = policy.State(target="chair")
    source = 1000000000
    frame = ("odom",)
    first = policy.PlanarPose(1000, frame, 0., 0., 0.)
    last = policy.PlanarPose(1150, frame, .2, 0., 0.)
    card._obstacle_poses.extend([(source, first), (1150000000, last)])
    depth_input(card, source, 5000)
    clock[0] = 1150
    depth_input(card, 1150000000, 850)
    detector_input(card, source)
    objects, scene_depth, _, receipt = card._observation_snapshot(with_capture_timing=True)
    policy.step(detections=objects, depth=scene_depth, target_observation=scene_depth["target_observation"],
                         odom={"vx": 0., "vy": 0., "wz": 0., "received_ms": 1150, "obstacle_pose": last},
                         config=card._config, state=state, dt=.1, objects_ms=receipt)
    track = state.tracker.track
    assert track.measured_point.point == pytest.approx((5., 0.))
    assert track.measured_point.capture_pose == first and track.measured_point.observation_ms == 1005
    assert track.position == pytest.approx((4.8, 0.))


def test_separate_registered_streams_use_only_the_configured_clock_skew(monkeypatch):
    card, clock = card_and_clock(monkeypatch, depth_topic="/front/hardware_depth")
    vendor = dict(card._depth_vendor)
    binding = card._binding
    declarations = {topic: dict(schema="motus.camera/1", id="front", topic=topic, width=640, height=480,
                                K=[400, 0, 320, 0, 400, 240, 0, 0, 1], D=[0.]*5, distortion_model="pinhole",
                                vendor=vendor) for topic in binding.values()}
    card._cfg["target_pair_max_delta_ns"] = 2_000_000  # synthetic calibrated registration budget
    card._adopt_camera(declarations, binding)
    detector_input(card, 1000000000)
    depth_input(card, 1001000000, 2500)
    pair = scene(card).get("target_observation")
    assert pair is not None and pair.depth["source_stamp_ns"] == 1001000000 and pair.capture_ms == 1000
    clock[0] = 1110
    depth_input(card, 1100000000, 2000)
    detector_input(card, 1103000000)
    assert scene(card).get("target_observation") is None
    shifted = dict(declarations[binding["objects"]], K=[400, 0, 240, 0, 400, 240, 0, 0, 1])
    card._adopt_camera(dict(declarations, **{binding["objects"]: shifted}), binding)
    detector_input(card, 1110000000)
    depth_input(card, 1110000000, 2500)
    assert scene(card).get("target_observation") is None


@pytest.mark.parametrize("blocked", [False, True])
def test_pending_target_pair_does_not_block_publisher_or_next_planning_tick(monkeypatch, blocked):
    from test_navi_dwa_publish import direct_tracking_card
    card, packets, clock = direct_tracking_card(monkeypatch, body=False)
    objects, depth, odom, _ = card._observation_snapshot(with_capture_timing=True)
    monkeypatch.setattr(card, "_observation_snapshot", plugin.NaviPlugin._observation_snapshot.__get__(card))
    binding = {"objects": "/front/jpeg/objects", "depth_map": "/front/jpeg/visual_depth"}
    camera = {"schema": "motus.camera/1", "id": "front", "width": 640, "height": 480,
              "K": [420, 0, 320, 0, 420, 240, 0, 0, 1], "half_fov_rad": .65,
              "vendor": {"frame_id": "front_optical", "timestamp_semantics": "source_capture_mapped",
                         "clock_reference": {"clock_id": "host_realtime", "timestamp_basis": "host_realtime",
                                             "domain_id": "boot1"}}}
    card._binding = binding
    card._adopt_camera({topic: dict(camera, topic=topic) for topic in binding.values()}, binding)
    def speed_at(stamp, velocity):
        speed = dict(schema="motus.odom/1", stamp_ms=stamp, frame="body", twist=[velocity, 0., 0., 0., 0., 0.],
                     units={"linear": "m/s", "angular": "rad/s", "length": "m"})
        card._on_string("odom", SimpleNamespace(data=json.dumps(speed)))

    def image_at(stamp, pixels):
        card._on_depth_map(SimpleNamespace(header=SimpleNamespace(
            stamp=SimpleNamespace(sec=stamp // 1000, nanosec=stamp % 1000 * 10**6), frame_id="front_optical"),
            data=zlib.compress(pixels.tobytes())))

    pixels = np.rint(depth["map"] * 1000).astype("<u2")
    image_at(1000, pixels)
    speed_at(1000, .1)
    payload = dict(objects, source_stamp_ns=1_000_000_000, source_frame_id="front_optical")
    card._on_string("objects", SimpleNamespace(data=json.dumps(payload)))
    original_pair = scene(card)["target_observation"]
    card._tick()
    first, = packets
    work = card._scheduled_command
    assert first["values"][0] > 0 and work.forward_check.direct_association is not None
    # Keep the independent motion stream continuous while the detector waits
    # for range; a feedback gap is a separate planning constraint.
    for stamp in (1100, 1200):
        clock[0] = stamp
        speed_at(stamp, .1)
    clock[0] = 1300
    card._on_string("objects", SimpleNamespace(data=json.dumps(dict(payload, source_stamp_ns=1_290_000_000))))
    speed_at(1300, .3)
    if blocked:
        pixels[220:370, 302:338] = 250
    image_at(1300, pixels)
    current_scene = scene(card)
    retained = current_scene["target_observation"]
    assert retained.revision is original_pair.revision
    assert retained.observation_ms == original_pair.observation_ms
    assert retained.depth["source_stamp_ns"] == 1_000_000_000
    assert current_scene["source_stamp_ns"] == 1_300_000_000
    original_end = work.expires_ms
    import threading
    worker = threading.Thread(target=card._dispatch_command, daemon=True)
    worker.start()
    worker.join(timeout=2.)
    assert not worker.is_alive()
    assert original_end <= clock[0]
    assert len(packets) == 1 and card._scheduled_command is None
    card._tick()
    assert len(packets) == 2
    if blocked:
        assert not any(packets[-1]["values"])
    else:
        assert packets[-1]["values"][0] > 0
        # The associated detector refreshes visibility, while the range still
        # owns its first metric receipt. Both dependencies bound the new plan.
        fix = card._state.tracker.track.measured_point
        assert fix.metric_receipt_ms == original_pair.depth["frame_id"] == 1000
        assert fix.visibility_receipt_ms == 1300
        end = packets[-1]["stamp_ms"] + packets[-1]["ttl_ms"]
        assert end <= fix.metric_receipt_ms + card._config.depth_age_limit_ms
        assert end <= fix.visibility_receipt_ms + card._config.max_obs_age_ms
        assert packets[-1]["obs_stamp_ms"] == 1000


def test_capture_clock_rollback_cannot_join_a_pre_reset_pending_sample(monkeypatch):
    card, clock = card_and_clock(monkeypatch)
    depth_input(card, 1_000_000_000, 2200)
    detector_input(card, 1_000_000_000)
    original = scene(card)["target_observation"]
    detector_input(card, 1_001_000_000)
    # Both the declared mapped capture clock and the local wall time rolled back.
    clock[0] = 300
    depth_input(card, 295_000_000, 800)
    detector_input(card, 295_000_000)
    pair = scene(card)["target_observation"]
    assert pair.source_key != original.source_key and pair.capture_ms == 295
    depth_input(card, 1_001_000_000, 2300)
    assert scene(card).get("target_observation") is pair
    assert scene(card)["source_stamp_ns"] == 295_000_000


def test_individually_wrong_detector_optical_frame_cannot_supply_range(monkeypatch):
    card, _ = card_and_clock(monkeypatch)
    frame = np.ones((480, 640), np.float32)
    card._set_depth_map(frame, source_stamp_ns=1_000_000_000, source_frame=None, received_ms=1005)
    payload = {"source_stamp_ns": 1_000_000_000, "source_frame_id": "another_lens", "objects": []}
    card._on_string("objects", SimpleNamespace(data=json.dumps(payload)))
    assert scene(card).get("target_observation") is None


def test_earlier_callback_finishing_after_newer_scene_keeps_epoch_and_receipts(monkeypatch):
    from threading import Event, Thread

    card, clock = card_and_clock(monkeypatch)
    a, b = 1000000001, 1100000002
    entered, release = Event(), Event()
    decode = plugin.depth_mod.decode

    def delayed_decode(data):
        frame = decode(data)
        if frame[0, 0] > 2.:
            entered.set()
            assert release.wait(3)
        return frame

    monkeypatch.setattr(plugin.depth_mod, "decode", delayed_decode)
    epoch = card._pair_source
    thread = Thread(target=depth_input, args=(card, a, 3100))
    thread.start()
    try:
        assert entered.wait(3)
        clock[0] = 1105
        depth_input(card, b, 800)
        detector_input(card, a)
    finally:
        release.set()
        thread.join(3)
    assert not thread.is_alive()
    result = scene(card)
    assert result["source_stamp_ns"] == b and result["frame_id"] == 1105
    pair = result["target_observation"]
    assert pair.source_key == epoch and pair.depth["frame_id"] == 1005
    assert pair.depth["source_stamp_ns"] == a and pair.capture_ms == 1000


def test_conflicting_full_frame_fields_of_view_do_not_register():
    from plugins.navi.camera import registered_target_source

    binding = {"objects": "/front/jpeg/objects", "depth_map": "/front/jpeg/visual_depth"}
    declared = {"id": "front", "width": 640, "height": 480, "half_fov_rad": .6}
    assert registered_target_source(binding, declared, dict(declared, half_fov_rad=.4)) is None


def test_diagnostic_records_unmatched_ingress_for_capacity_measurement(monkeypatch):
    card, clock = card_and_clock(monkeypatch)
    depth_input(card, 1000000001, 2100)
    clock[0] = 1120
    detector_input(card, 1050000001)
    info = card._info()["target_pairing"]
    estimate = info["samples"][-1]
    assert estimate["timing"] == "receipt" and estimate["capture_ms"] is None
    assert estimate["source_stamp_ns"] == 1050000001 and estimate["depth_stamp_ns"] == 1000000001
    rows = info["recent_inputs"]
    assert [(row["role"], row["source_stamp_ns"], row["receipt_ms"]) for row in rows] == [
        ("depth", 1000000001, 1005), ("objects", 1050000001, 1120)]
    assert rows[-1]["detector_publication_s"] == 1.12


def test_pair_correction_during_serialization_does_not_recheck_the_selected_packet(monkeypatch):
    from dataclasses import replace
    from test_navi_dwa_publish import direct_tracking_card

    card, packets, _ = direct_tracking_card(monkeypatch, body=False)
    objects, depth, odom, receipt = card._observation_snapshot(with_capture_timing=True)
    before = depth["target_observation"]
    card._target_observation = before
    monkeypatch.setattr(card, "_observation_snapshot", lambda **_: (
        objects, dict(depth, target_observation=card._target_observation), odom, receipt))
    message = card.next_command()
    assert message["values"][0] > 0
    dumps = json.dumps

    def correct_capture_geometry(payload, *args, **kwargs):
        if payload.get("schema") == "motus.control/1":
            # An immutable revision can arrive with an identical image and both
            # original receipts during transport serialization.
            card._target_observation = replace(before, depth=dict(before.depth, mount_accuracy_validated=True))
        return dumps(payload, *args, **kwargs)

    monkeypatch.setattr(json, "dumps", correct_capture_geometry)
    card._stage_command(message, card._output_epoch)
    assert card._target_observation is not before
    packet, = packets
    assert packet["values"] == message["values"]
    assert packet["obs_stamp_ms"] == message["obs_stamp_ms"]
    assert packet["stamp_ms"] + packet["ttl_ms"] == message["stamp_ms"] + message["ttl_ms"]


def test_unstamped_cached_bearing_counts_only_its_first_receipt(monkeypatch):
    from plugins.navi import policy

    card, _ = card_and_clock(monkeypatch)
    payload = {"objects": [{"name": "chair", "confidence": .99, "position": [0, 0], "bbox": [220, 120, 420, 360]}]}
    card._on_string("objects", SimpleNamespace(data=json.dumps(payload)))
    depth_input(card, 1000000001, 1200)
    state = policy.State(target="chair")
    for _ in range(4):
        objects, depth, odom, receipt = card._observation_snapshot(with_capture_timing=True)
        policy.step(detections=objects, depth=depth, target_observation=None, odom=odom, config=card._config,
                    state=state, dt=.05, objects_ms=receipt)
    assert state.tracker.track.hits == 1 and not state.tracker.track.range_known


def test_late_pair_checks_person_front_on_the_next_plan_at_unchanged_visual_receipt(monkeypatch):
    from navi_acquisition import acquired_scene
    from test_navi_dwa_publish import direct_tracking_card

    card, _, _ = direct_tracking_card(monkeypatch, body=False)
    objects, depth, odom, receipt = card._observation_snapshot(with_capture_timing=True)
    person = dict(objects["objects"][0], bbox_norm=(.48, .12, .52, .26))
    objects = dict(objects, objects=[person])
    # The detector's first receipt precedes its range. The old depth image
    # cannot be silently changed while retaining an already-consumed pair.
    previous = dict(depth, frame_id=900, capture_ms=900, source_stamp_ns=900, target_observation=None)
    snapshot = [(objects, previous, odom, receipt)]
    monkeypatch.setattr(card, "_observation_snapshot", lambda **_: snapshot[0])
    card.next_command()
    near = dict(depth, map=np.full(depth["map"].shape, .65), ground=None)
    latest = acquired_scene(objects, near, odom, receipt)
    snapshot[0] = latest
    message = card.next_command()
    assert latest[1]["target_observation"].observation_ms == receipt
    assert message is not None and not any(message["values"][:2])


def test_blocked_newer_exposure_finishing_after_delayed_clear_wins(monkeypatch):
    from threading import Event, Thread

    card, clock = card_and_clock(monkeypatch)
    entered, release = Event(), Event()
    bands = plugin.depth_mod.nearest_by_band

    def delayed_bands(frame):
        if frame[0, 0] < 1:
            entered.set()
            assert release.wait(4)
        return bands(frame)

    monkeypatch.setattr(plugin.depth_mod, "nearest_by_band", delayed_bands)
    clock[0] = 1110
    thread = Thread(target=depth_input, args=(card, 1100 * 10**6, 350))
    thread.start()
    try:
        assert entered.wait(4)
        clock[0] = 1115
        depth_input(card, 1000 * 10**6, 4400)
    finally:
        release.set()
        thread.join(4)
    assert not thread.is_alive()
    depth_input(card, 1100 * 10**6, 350)
    latest = scene(card)
    assert latest["source_stamp_ns"] == 1100 * 10**6
    assert latest["frame_id"] == 1110 and latest["map"][0, 0] == pytest.approx(.35)


def test_unmapped_replay_of_both_outputs_preserves_obstacle_source_floor(monkeypatch):
    card, clock = card_and_clock(monkeypatch, mapped=False)
    key = card._pair_source
    for receipt, source, mm in ((1005, 1000, 4400), (3005, 3000, 350), (5005, 1000, 4400)):
        clock[0] = receipt
        detector_input(card, source * 10**6)
        depth_input(card, source * 10**6, mm)
    assert card._pair_source == key
    assert card._depth_source_ns == 3000 * 10**6 and card._depth_ms == 3005
    assert scene(card) is None


def test_depth_history_owns_array_headers_without_copying_lookup_pixels():
    import warnings
    from plugins.navi.timing import DepthHistory

    history = DepthHistory(retain_ms=100, max_frames=2)
    original = np.frombuffer(bytes(24), dtype=np.float32).reshape(2, 3)
    history.add(dict(source_key=("camera",), source_stamp_ns=1, map=original))
    record = history.match(("camera",), 1, max_delta_ns=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        original.shape = (6,)
        assert record["map"].shape == (2, 3)
        header = record["map"]
        try:
            header.dtype = np.uint8
        except (ValueError, TypeError, AttributeError):
            pass
    reread = history.match(("camera",), 1, max_delta_ns=0)
    assert reread is record and reread["map"].dtype == np.float32
    assert np.shares_memory(original, reread["map"]) and not reread["map"].flags.writeable


def test_registered_nearest_pairs_do_not_rewind_or_reuse_a_metric_capture(monkeypatch):
    card, clock = card_and_clock(monkeypatch, depth_topic="/front/hardware_depth")
    binding = card._binding
    declarations = {topic: dict(schema="motus.camera/1", id="front", topic=topic, width=640, height=480,
                                K=[400, 0, 320, 0, 400, 240, 0, 0, 1], D=[0.] * 5,
                                distortion_model="pinhole", vendor=card._depth_vendor) for topic in binding.values()}
    card._cfg["target_pair_max_delta_ns"] = 5 * 10**6
    card._adopt_camera(declarations, binding)
    clock[0] = 1010
    depth_input(card, 1005 * 10**6, 2600)
    detector_input(card, 1000 * 10**6)
    original = scene(card)["target_observation"]
    assert original.capture_ms == 1000 and original.depth["capture_ms"] == 1005
    assert original.depth_observation_ms == 1005
    depth_input(card, 1001 * 10**6, 600)
    for detector_ms in (1001, 1004):
        detector_input(card, detector_ms * 10**6)
        assert scene(card).get("target_observation") is None
    depth_input(card, 1006 * 10**6, 2500)
    assert scene(card)["target_observation"].depth["capture_ms"] == 1006


def test_pending_detector_keeps_revocation_live_without_retaining_source_pixels(monkeypatch):
    import gc
    import weakref
    from plugins.navi.track import Tracker

    card, clock = card_and_clock(monkeypatch)
    card._depth_history.max_frames = 1
    depth_input(card, 1000 * 10**6, 4000)
    detector_input(card, 1000 * 10**6)
    tracker = Tracker()
    objects, depth, _, receipt = card._observation_snapshot(with_capture_timing=True)
    pair = depth["target_observation"]
    track = tracker.step(detections=objects, depth=depth, target_observation=pair, target="chair", config=card._config,
                         ego=(0., 0., 0.), dt=.01, receipt_ms=receipt)
    token = track.measured_point.revision
    pixels = weakref.ref(pair.depth)
    clock[0] = 1105
    depth_input(card, 1090 * 10**6, 1200)
    detector_input(card, 1100 * 10**6)
    del pair, depth
    gc.collect()
    assert pixels() is None

    # The real ROS string adapter commits pose metadata under the observation
    # lock. A fresh reader must see revocation before surface reprojection runs.
    observed = []
    monkeypatch.setattr(card, "_refresh_paired_surface", lambda: observed.append(scene(card)))
    pose = dict(stamp_ms=1000, frame_id="odom", child_frame_id="base_link", position=[.2, 0., 0.],
                quaternion=[0., 0., 0., 1.])
    card._on_string("odom", SimpleNamespace(data=json.dumps(dict(schema="motus.odom/1", stamp_ms=1000, pose=pose))))
    latest, = observed
    assert token in latest["superseded_target_revisions"]
    # Newer, independently received pixels may supply a weak estimate. They
    # cannot restore the revoked capture or retain its source pixel storage.
    estimate = latest["target_observation"]
    assert estimate.receipt_associated and estimate.capture_ms is None
    assert estimate.depth["source_stamp_ns"] == 1090 * 10**6
    assert latest["source_stamp_ns"] == 1090 * 10**6 and track.measured_point.observation_ms == 1005


def test_late_detector_cannot_publish_a_range_from_already_corrected_capture_geometry(monkeypatch):
    card, _ = card_and_clock(monkeypatch)
    depth_input(card, 1000 * 10**6, 4000)
    pose = dict(stamp_ms=1000, frame_id="odom", child_frame_id="base_link", position=[.2, 0., 0.],
                quaternion=[0., 0., 0., 1.])
    card._on_string("odom", SimpleNamespace(data=json.dumps(dict(schema="motus.odom/1", stamp_ms=1000, pose=pose))))
    before_rebuild = []
    refresh = card._refresh_target_geometry

    def observe_before_rebuild():
        before_rebuild.append(scene(card).get("target_observation"))
        refresh()

    monkeypatch.setattr(card, "_refresh_target_geometry", observe_before_rebuild)
    detector_input(card, 1000 * 10**6)
    early, = before_rebuild
    assert early is None or early.depth["obstacle_capture_pose"].x == .2
    pair = scene(card)["target_observation"]
    assert pair.capture_ms == 1000 and pair.depth["obstacle_capture_pose"].x == .2


@pytest.mark.parametrize("name", ["person", "chair"])
def test_preview_keeps_the_box_and_image_but_withholds_a_revoked_range(monkeypatch, name):
    import queue
    from plugins.navi.track import CONFIRMED, Track

    card, clock = card_and_clock(monkeypatch)
    ns = 1000_000_000
    depth_input(card, ns, 1950)
    payload = {"timestamp": 1., "source_stamp_ns": ns, "source_frame_id": "front_optical",
               "objects": [{"name": name, "confidence": .99, "position": [0., 0.], "bbox": [220, 120, 420, 360]}]}
    card._on_string("objects", SimpleNamespace(data=json.dumps(payload)))
    pair = card._usable_target_pair()
    assert pair is not None
    box = tuple(pair.detections["objects"][0]["bbox_norm"])
    card._state.target = name
    track = Track(mean=np.array([1.95, 0., 0., 0.]), cov=np.eye(4), hue="", name=name, state=CONFIRMED,
                  source=ns, front_required=name == "person", front_box=box, front_fix=(1.95, 0.))
    track.record_range(1.95, (1.95, 0.), pair.depth, revision=pair.revision)
    card._state.tracker.track = track
    card._view_queue = queue.Queue()
    card._image_jpeg, card._image_ms = b"frame", clock[0]
    for revoked in (False, True):
        if revoked:
            card._superseded_pair_revisions.add(pair.revision)
        card._view_next_at = 0.
        card._publish_view()
        view = card._view_queue.get_nowait()
        shown_box, metres = card._box_for(view)
        assert tuple(shown_box) == box and view["jpeg"] == b"frame"
        if revoked:
            assert metres is None
        else:
            assert metres == pytest.approx(1.95)


@pytest.mark.parametrize("mapped", [False, True])
@pytest.mark.parametrize("depth_source,depth_receipt", [(1000, 1190), (1000, 1260), (1050, 1070)])
def test_staggered_same_camera_inputs_supply_current_control_range(monkeypatch, mapped, depth_source, depth_receipt):
    from plugins.navi import policy

    card, clock = card_and_clock(monkeypatch, mapped=mapped)
    card._state = policy.State(target="chair")
    detector_input(card, 1000 * 10**6)
    for receipt, fn in sorted([(1210, lambda: detector_input(card, 1200 * 10**6)),
                               (depth_receipt, lambda: depth_input(card, depth_source * 10**6, 800))]):
        clock[0] = receipt
        fn()
    objects, depth, odom, received = card._observation_snapshot(with_capture_timing=True)
    pair = depth.get("target_observation")
    assert pair is not None
    assert objects["source_stamp_ns"] == 1200 * 10**6 and received == 1210
    assert pair.detections["source_stamp_ns"] == 1000 * 10**6
    assert pair.depth["source_stamp_ns"] == depth_source * 10**6
    # No control tick has consumed the temporary receipt estimate, so a later
    # bracket may still install the known acquisition geometry.
    assert pair.capture_ms == (1000 if mapped else None)
    decision = policy.step(detections=objects, depth=depth, target_observation=pair, odom=odom,
                           state=card._state, config=card._config, dt=.1, objects_ms=received)
    assert decision.distance_m == pytest.approx(.8), (decision, card._state.tracker.track)
    assert card._state.tracker.track.latest_source == objects["source_stamp_ns"]
    assert card._state.tracker.track.measured_point.observation_ms == min(depth_receipt, 1210)
    assert card._state.tracker.track.measured_range_m == pytest.approx(.8)
    clock[0] = min(depth_receipt, 1210) + 500
    assert (scene(card) or {}).get("target_observation") is None


@pytest.mark.parametrize("mapped,axes", [(False, None), (True, [0., None, 0.]), (True, [0., 0., 0.])])
def test_same_camera_range_survives_optional_clock_and_velocity_axes(monkeypatch, mapped, axes):
    from plugins.navi import local_path, policy
    card, clock = card_and_clock(monkeypatch, mapped=mapped)
    card._state = policy.State(target="chair")
    card._config.depth_intrinsics = plugin.camera_mod.HorizontalIntrinsics(640, 400., 320.)
    card._depth_vertical = (480, 400., 240.)
    card._config.local_geometry = local_path.camera_square(card._config.depth_intrinsics, card._depth_vertical,
                                                           .2, half_length=.3, at_front=True)
    card._config.local_planning = True
    if axes:
        card._binding["odom"] = "/odom"
        card._config.odom_expected = True
        card._adopt_odom_interface(dict(schema="motus.odom/1", topic="/odom", rate_hz=10,
                                        timing=dict(stamp_source="robot", max_measurement_delay_ms=10)),
                                   bound_topic="/odom")
    for stamp in (1000, 1100, 1200):
        clock[0] = stamp + 5
        if axes:
            vx, vy, wz = axes
            packet = dict(schema="motus.odom/1", valid=True, stamp_ms=stamp, frame="body",
                          twist=[vx, vy, None, None, None, wz])
            card._on_string("odom", SimpleNamespace(data=json.dumps(packet)))
        pixels = np.full((480, 640), 5000, dtype="<u2")
        pixels[150:330, 245:395] = 800
        card._on_depth_map(SimpleNamespace(data=zlib.compress(pixels.tobytes()), header=SimpleNamespace(
            stamp=SimpleNamespace(sec=stamp // 1000, nanosec=stamp % 1000 * 10**6), frame_id="front_optical")))
        detector_input(card, stamp * 10**6)
        objects, depth, odom, received = card._observation_snapshot(with_capture_timing=True)
        decision = policy.step(detections=objects, depth=depth, target_observation=depth["target_observation"],
                               odom=odom, config=card._config, state=card._state, dt=.1, objects_ms=received)
        if axes:
            assert odom["vy"] == axes[1]
        if decision.status == policy.ARRIVED:
            break
    assert decision.distance_m == pytest.approx(.8), (decision, card._state.tracker.track)
    assert decision.status == policy.ARRIVED and not any(decision.values)


@pytest.fixture
def receipt_camera_publisher(monkeypatch):
    from test_navi_dwa_publish import direct_tracking_card

    card, packets, clock = direct_tracking_card(monkeypatch, body=False)
    objects, depth, _, _ = card._observation_snapshot(with_capture_timing=True)
    monkeypatch.setattr(card, "_observation_snapshot", plugin.NaviPlugin._observation_snapshot.__get__(card))
    binding = {"objects": "/front/jpeg/objects", "depth_map": "/front/jpeg/visual_depth"}
    camera = dict(schema="motus.camera/1", id="front", width=640, height=480,
                  K=[420, 0, 320, 0, 420, 240, 0, 0, 1], distortion_model="pinhole",
                  vendor=dict(frame_id="front_optical"))
    card._binding = binding
    assert not card._adopt_camera({topic: dict(camera, topic=topic) for topic in binding.values()}, binding)
    pixels = np.rint(depth["map"] * 1000).astype("<u2")
    return card, packets, clock, objects, pixels


@pytest.mark.parametrize("phase", ["exact", "bracketed"])
def test_receipt_timed_pair_drives_scheduled_publisher(receipt_camera_publisher, phase):
    card, packets, clock, objects, pixels = receipt_camera_publisher
    data = zlib.compress(pixels.tobytes())
    for stamp in (1000, 1200, 1400):
        clock[0] = stamp
        speed = dict(schema="motus.odom/1", stamp_ms=stamp, frame="body", twist=[.1, 0., 0., 0., 0., 0.])
        card._on_string("odom", SimpleNamespace(data=json.dumps(speed)))
        if stamp != 1000 or phase == "exact":
            exposure = stamp if phase == "exact" else stamp - 150
            header = SimpleNamespace(stamp=SimpleNamespace(sec=exposure // 1000,
                                     nanosec=exposure % 1000 * 10**6), frame_id="front_optical")
            card._on_depth_map(SimpleNamespace(header=header, data=data))
        payload = dict(objects, source_stamp_ns=stamp * 10**6, source_frame_id="front_optical")
        card._on_string("objects", SimpleNamespace(data=json.dumps(payload)))
        if stamp != 1000 or phase == "exact":
            pair = scene(card)["target_observation"]
            assert pair.capture_ms is None
            card._tick()
            assert packets and packets[-1]["stamp_ms"] == stamp and packets[-1]["values"][0] > 0.
            assert packets[-1]["ttl_ms"] + stamp <= pair.observation_ms + card._config.max_obs_age_ms

    # A closer person above the obstacle grid is consumed by the next plan.
    # The transport timer keeps the original command and original window.
    check = card._scheduled_command.forward_check
    assert check is not None
    first = packets[-1]
    original_end = card._scheduled_command.expires_ms
    clock[0] = 1410
    pixels[55:126, 300:343] = 400
    header = SimpleNamespace(stamp=SimpleNamespace(sec=1, nanosec=410_000_000), frame_id="front_optical")
    card._on_depth_map(SimpleNamespace(header=header, data=zlib.compress(pixels.tobytes())))
    person = dict(objects["objects"][0], bbox_norm=[.48, .12, .52, .25])
    payload = dict(objects, source_stamp_ns=1410 * 10**6, source_frame_id="front_optical", objects=[person])
    card._on_string("objects", SimpleNamespace(data=json.dumps(payload)))
    count = len(packets)
    card._dispatch_command()
    packet, = packets[count:]
    assert packet["values"] == first["values"]
    assert packet["obs_stamp_ms"] == first["obs_stamp_ms"]
    assert packet["stamp_ms"] + packet["ttl_ms"] == original_end
    card._tick()
    assert not any(packets[-1]["values"][:2])


def test_late_person_depth_uses_original_receipt_for_planning_standoff(receipt_camera_publisher):
    card, packets, clock, objects, pixels = receipt_camera_publisher

    def speed(stamp, vx):
        clock[0] = stamp
        odom = dict(schema="motus.odom/1", stamp_ms=stamp, frame="body", twist=[vx, 0., 0., 0., 0., 0.])
        card._on_string("odom", SimpleNamespace(data=json.dumps(odom)))

    def detect(stamp, entries):
        payload = dict(objects, objects=entries, source_stamp_ns=stamp * 10**6, source_frame_id="front_optical")
        card._on_string("objects", SimpleNamespace(data=json.dumps(payload)))

    def depth(stamp):
        header = SimpleNamespace(stamp=SimpleNamespace(sec=stamp // 1000, nanosec=stamp % 1000 * 10**6),
                                 frame_id="front_optical")
        card._on_depth_map(SimpleNamespace(header=header, data=zlib.compress(pixels.tobytes())))

    speed(1000, .1)
    depth(1000)
    detect(1000, objects["objects"])
    card._tick()
    first, = packets
    assert first["values"][0] == pytest.approx(.3)

    speed(1100, .5)
    detect(1100, [dict(name="person", confidence=.95, position=[0., -.7], bbox_norm=[.46, .07, .54, .21])])
    speed(1360, .5)
    # The person's upper box sits above the obstacle grid. Its independent
    # clearance accounts for movement since the JPEG was first observed.
    pixels[30:105, 290:350] = 1175
    depth(1100)
    pair = scene(card)["target_observation"]
    assert pair.capture_ms is None and pair.observation_ms == 1100 and pair.depth["frame_id"] == 1360
    card._dispatch_command()
    assert packets == [first] and card._scheduled_command is None
    card._tick()
    first, stopped = packets
    assert stopped["values"] == [0.] * 6
    assert pair.observation_ms == 1100 and pair.depth["frame_id"] == 1360


@pytest.mark.parametrize("with_box", [True, False])
@pytest.mark.parametrize("change", ["unrelated", "missing", "moved", "ambiguous"])
def test_only_continuously_corroborated_regions_supply_async_range(monkeypatch, with_box, change):
    from plugins.navi.track import Tracker

    card, clock = card_and_clock(monkeypatch, mapped=False)
    chair = dict(name="chair", position=[0., 0.], confidence=.95)
    if with_box:
        chair["bbox_norm"] = [.4, .4, .6, .6]
    other = dict(name="plant", confidence=.99, position=[.75, -.2])
    changed = dict(chair, position=[.7, 0.])
    if with_box:
        changed["bbox_norm"] = [.75, .4, .95, .6]
    def detect(stamp, objects):
        clock[0] = stamp + 10
        card._on_string("objects", SimpleNamespace(data=json.dumps(dict(objects=objects,
            source_frame_id="front_optical", source_stamp_ns=stamp * 10**6))))
    detect(1000, [chair])
    changes = dict(unrelated=[chair, other], missing=[], moved=[changed], ambiguous=[chair, chair])
    detect(1200, changes[change])
    clock[0] = 1260
    depth_input(card, 1000 * 10**6, 2300)
    # Detector centres fluctuate even while the same sampling windows overlap.
    detect(1400, [other, dict(chair, position=[.02, -.02])])
    objects, depth, _, receipt = card._observation_snapshot(with_capture_timing=True)
    pair = depth.get("target_observation")
    if change != "unrelated":
        assert pair is None
        return
    assert pair is not None and pair.observation_ms == 1260
    assert pair.detector_receipt_ms == 1010 and pair.visibility_receipt_ms == 1410
    for obj, expected in [("chair", 2.3), ("plant", None)]:
        track = Tracker().step(detections=objects, depth=depth, target_observation=pair, target=obj,
                               config=card._config, ego=(0., 0., 0.), dt=.1, receipt_ms=receipt)
        assert track is not None
        if expected is None:
            assert not track.range_known and track.measured_point is None
        else:
            assert track.range_m == pytest.approx(expected)
            assert track.measured_point.capture_ms is None and track.measured_point.observation_ms == 1260


def test_partial_complete_transitions_keep_component_floor_and_break_coverage(monkeypatch):
    from test_navi_dwa_registration import _robot_velocity
    card, clock = card_and_clock(monkeypatch)
    card._adopt_odom_interface(dict(schema="motus.odom/1", rate_hz=10, timing={"stamp_source": "robot"}))
    for stamp, vy, epoch in [(1000, None, 1), (1100, .1, 1), (1200, None, 1), (1300, None, 1),
                             (1400, None, 2), (1500, .1, 2)]:
        clock[0] = stamp + 5
        odom = _robot_velocity(card, clock[0], stamp, .2, vy=vy, vendor=dict(clock_epoch=epoch))
        assert odom["vx"] == .2 and odom["vy"] == vy
        assert ("velocity_timeline" in odom) == (vy is not None)
        if stamp == 1200:
            partial_revision = card._motion_revision
        elif stamp == 1300:
            assert card._motion_revision == partial_revision
            late = _robot_velocity(card, clock[0], stamp - 50, 2., vy=None, vendor=dict(clock_epoch=epoch))
            assert late["vx"] == .2 and late["source_sample_id"] == stamp
    assert odom["velocity_timeline"].at(1100) is None and odom["velocity_timeline"].at(1450) is None
    stale_epoch = _robot_velocity(card, clock[0], 1500, 2., vy=.1, vendor=dict(clock_epoch=1))
    assert stale_epoch["vx"] == .2


def test_point_then_box_person_needs_pixels_from_a_box_to_establish_front(monkeypatch):
    from plugins.navi.track import Tracker
    card, clock = card_and_clock(monkeypatch, mapped=False)
    card._config.depth_intrinsics = plugin.camera_mod.HorizontalIntrinsics(640, 400., 320.)
    tracker = Tracker()
    person = dict(name="person", confidence=.95, position=[0., 0.])
    def detector(stamp):
        clock[0] = stamp + 5
        card._on_string("objects", SimpleNamespace(data=json.dumps(dict(objects=[person],
                       source_stamp_ns=stamp * 10**6, source_frame_id="front_optical"))))
    def update():
        objects, depth, _, receipt = card._observation_snapshot(with_capture_timing=True)
        pair = depth["target_observation"]
        return tracker.step(detections=objects, depth=depth, target_observation=pair, target="person",
                            config=card._config, ego=(0., 0., 0.), dt=.1, receipt_ms=receipt)
    detector(1000)
    clock[0] = 1060
    depth_input(card, 1050 * 10**6, 800)
    person["bbox_norm"] = [.45, .435, .55, .565]
    detector(1200)
    track = update()
    assert track.front_required and not track.navigation_range_known and track.measured_point is None
    depth_input(card, 1200 * 10**6, 800)
    assert update() is track
    assert track.navigation_range_known and track.measured_range_m == pytest.approx(.8, abs=.01)


@pytest.mark.parametrize("rate_hz", [30, 60])
def test_depth_history_keeps_fresh_frames_until_delayed_detection_returns(monkeypatch, rate_hz):
    card, clock = card_and_clock(monkeypatch)
    for index in range(int(rate_hz * .32) + 1):
        stamp = 1000 + round(index * 1000 / rate_hz)
        clock[0] = stamp
        depth_input(card, stamp * 10**6, 2500)
    clock[0] = 1320
    detector_input(card, 1000 * 10**6)
    pair = scene(card).get("target_observation")
    assert pair is not None
    assert pair.depth["source_stamp_ns"] == 1000 * 10**6 and pair.observation_ms == 1000
    assert pair.depth["map"][240, 320] == pytest.approx(2.5)
    clock[0] = 1510
    assert (scene(card) or {}).get("target_observation") is None


def test_default_history_keeps_sixty_hz_for_the_observation_window(monkeypatch):
    card, clock = card_and_clock(monkeypatch)
    for index in range(31):
        stamp = 1000 + round(index * 1000 / 60)
        clock[0] = stamp
        depth_input(card, stamp * 10**6, 2500)
    assert len(card._depth_history._frames) == 31
    assert card._depth_history.bytes_used <= card._depth_history.max_bytes
    assert card._depth_history.max_bytes <= 64 * 1024**2


def test_depth_history_enforces_a_byte_budget_separately_from_time():
    from plugins.navi.timing import DepthHistory
    history = DepthHistory(retain_ms=500, max_bytes=100)
    for stamp in (1000, 1100, 1200):
        history.add(dict(source_key=("front",), source_stamp_ns=stamp * 10**6,
                         map=np.ones((3, 4), dtype=np.float32)))
    assert history.bytes_used == 96
    assert history.match(("front",), 1000 * 10**6, max_delta_ns=0) is None
    assert history.match(("front",), 1100 * 10**6, max_delta_ns=0) is not None
    history.clear()
    assert history.bytes_used == 0


@pytest.mark.parametrize("rate_hz", [30, 60])
def test_delayed_high_rate_depth_resumes_reacquisition_on_the_wire(receipt_camera_publisher, rate_hz):
    from plugins.navi import policy
    card, packets, clock, objects, pixels = receipt_camera_publisher
    card._state = policy.State(target="chair", reacquire_generation=1,
                               reacquire_receipt_ms=900, reacquire_source=900_000_000)
    objects = dict(objects, objects=[dict(obj, name="chair") for obj in objects["objects"]])
    data = zlib.compress(pixels.tobytes())
    events = [(1000 + round(i * 1000 / rate_hz), "depth") for i in range(int(rate_hz * .4) + 1)]
    events += [(stamp, "odom") for stamp in range(1000, 1401, 50)]
    events += [(1320, "objects")]
    for stamp, kind in sorted(events):
        clock[0] = stamp
        if kind == "depth":
            header = SimpleNamespace(stamp=SimpleNamespace(sec=stamp // 1000,
                                     nanosec=stamp % 1000 * 10**6), frame_id="front_optical")
            card._on_depth_map(SimpleNamespace(header=header, data=data))
        elif kind == "odom":
            speed = dict(schema="motus.odom/1", stamp_ms=stamp, frame="body", twist=[.1, 0., 0., 0., 0., 0.])
            card._on_string("odom", SimpleNamespace(data=json.dumps(speed)))
        else:
            card._on_string("objects", SimpleNamespace(data=json.dumps(dict(objects,
                source_stamp_ns=1000 * 10**6, source_frame_id="front_optical"))))
    clock[0] = 1400
    card._tick()
    assert card._state.reacquire_generation is None
    assert packets[-1]["stamp_ms"] == 1400 and packets[-1]["values"][0] > 0.
    assert scene(card)["target_observation"].observation_ms == 1000
