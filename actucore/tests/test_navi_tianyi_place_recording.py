"""Opt-in replay of Tianyi's recorded depth through the two saved-map place actions.

Set TIANYI_2F_MATCHES to the JSONL emitted by the Perception recording test and
TIANYI_2F_MAP_DB / TIANYI_2F_QUERY_DB to the corresponding archives. The query
directory contains the original info.json and live.json camera declarations.
TIANYI_2F_CONTROL_DESCRIPTOR optionally supplies the archived control-interface
JSON. Otherwise the test uses a twist descriptor with the recorded half-width.
"""
import json
import os
import sqlite3
import time
import zlib
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from test_navi_card import _card, _descriptor, _FakeNode


@pytest.fixture(scope="module")
def recording():
    if "TIANYI_2F_MATCHES" not in os.environ:
        pytest.skip("set TIANYI_2F_MATCHES to replay the Tianyi field recording")
    with Path(os.environ["TIANYI_2F_MATCHES"]).open() as source:
        grid = json.loads(next(source))["navigation_map"]
        matches = [json.loads(line) for line in source]
    reference = Path(os.environ["TIANYI_2F_MAP_DB"]).resolve(strict=True)
    manifest = json.loads((reference.parents[2] / "manifest.json").read_text())
    assert (grid["map_id"], grid["revision"]) == (manifest["id"], manifest["revision"])
    assert [(p["name"], p["x"], p["y"]) for p in grid["places"]] == [
        (p["name"], p["x"], p["y"]) for p in manifest["tags"][str(grid["revision"])]]

    query = Path(os.environ["TIANYI_2F_QUERY_DB"]).resolve(strict=True)
    with closing(sqlite3.connect(query.as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
        frames = db.execute("SELECT id,stamp,depth,calibration FROM Node JOIN Data USING(id) ORDER BY id").fetchall()
    assert len(frames) == len(matches) == 263 and sum(r[2] is not None for r in frames) == 87
    source = json.loads((query.parent / "info.json").read_text())["input_provenance"]
    mount = source["extrinsic_source"]
    sample = json.loads((query.parent / "live.json").read_text())[mount["topic"]]
    header = next(r[3] for r in frames if r[3] is not None)[:-48]
    assert np.frombuffer(header[:44], "<i4").tolist() == [0, 22, 1, 0, 640, 480, 9, 5, 9, 12, 12]
    depth_topic = "/nvidia_desktop/camera/head/depth"
    camera = dict(schema="motus.camera/1", topic=depth_topic, format="image/depth-zlib", width=640, height=480,
                  K=np.frombuffer(header[44:116], "<f8").tolist(), D=np.frombuffer(header[116:156], "<f8").tolist(),
                  vendor=dict(frame_id=mount["child_frame"], clock_id=sample["clock_id"], body_mount=mount,
                              clock_reference=source["clock_reference"], timestamp_semantics="source_capture_mapped"))
    descriptor_path = os.environ.get("TIANYI_2F_CONTROL_DESCRIPTOR")
    descriptor = (json.loads(Path(descriptor_path).read_text()) if descriptor_path
                  else _descriptor(footprint={"half_width": .30, "source": "estimate"}))
    return grid, matches, frames, sample, header, camera, descriptor


@pytest.mark.parametrize("tag", ["1", "2"])
def test_recorded_depth_drives_and_brakes_without_false_arrival(monkeypatch, request, recording, tag):
    import cv2

    grid, matches, frames, sample, header, camera, descriptor = recording
    depth, pose, map_topic = camera["topic"], "/pointcloud_slam/map_pose", "/pointcloud_slam/navigation_map"
    mount_topic = camera["vendor"]["body_mount"]["topic"]
    identity = {key: grid[key] for key in ("map_id", "revision", "segment_id", "frame_id")}
    packets, completions = [], []
    now = round(frames[0][1] * 1e9)
    latest_depth = latest_match = 0
    monkeypatch.setattr(time, "time", lambda: now * 1e-9)
    monkeypatch.setattr(time, "time_ns", lambda: now)
    node, card = _FakeNode(), _card(view_hz=0)
    request.addfinalizer(card.stop)

    def open_publisher():
        def publish(message):
            packets.append((now, latest_depth, latest_match, json.loads(message.data)))
        card._node, card._publisher = node, SimpleNamespace(publish=publish)

    monkeypatch.setattr(card, "_open_publisher", open_publisher)
    monkeypatch.setattr(card, "_post_acp", lambda *args: completions.append(args))
    start = card.dispatch("navi", dict(action="start", input_topics=[depth, map_topic, pose], camera_info=[camera],
                                      control_interface=descriptor, input_bindings={
                                          depth: "image/depth-zlib", map_topic: "data/navigation-map", pose: "state/map-pose"}))
    assert start["state"] == "running", start
    callbacks = {topic: cb for _, topic, cb, _ in node.subscription_details}

    def send(topic, data):
        callbacks[topic](SimpleNamespace(data=json.dumps(data)))

    send(map_topic, grid)
    action = None
    period = round(1e9 / card._rate_hz)
    tick = now + period
    for (node_id, stamp, png, calibration), m in zip(frames, matches):
        capture = round(stamp * 1e9)
        assert (m["id"], m["stamp_ns"]) == (node_id, capture)
        while tick < capture:
            now = tick
            card._tick()
            tick += period
        now = capture
        latest_match = (m["last_match_stamp_ms"] or 0) * 10**6
        send(pose, dict(identity, schema="motus.map_pose/1",
                        **{k: m.get(k) for k in ("stamp_ms", "last_match_stamp_ms", "status", "x", "y", "yaw")}))
        if png is not None:
            assert calibration[:-48] == header
            mount = np.eye(4)
            mount[:3] = np.frombuffer(calibration[-48:], "<f4").reshape(3, 4)
            # RTAB-Map packs the four bytes of each metric float into one BGRA pixel.
            bgra = cv2.imdecode(np.frombuffer(png, "u1"), cv2.IMREAD_UNCHANGED)
            assert bgra.dtype == np.uint8 and bgra.shape == (480, 640, 4)
            metres = bgra.view("<f4").reshape(480, 640)
            mm = np.rint(metres * 1000).astype("<u2")
            assert np.array_equal(mm == 0, metres == 0)
            latest_depth = capture
            send(mount_topic, dict(sample, matrix=mount.tolist(), stamp_ns=capture))
            sec, nsec = divmod(capture, 10**9)
            msg_header = SimpleNamespace(stamp=SimpleNamespace(sec=sec, nanosec=nsec), frame_id=sample["child_frame"])
            callbacks[depth](SimpleNamespace(header=msg_header, data=zlib.compress(mm.tobytes(), 1)))
            np.testing.assert_allclose(card.observation()[1]["body_from_optical"], mount, atol=1e-7)
            if not action and m["status"] == "localized":
                action = card.dispatch("navi", dict(action="navigate_to_place", tag_name=tag))
                assert action.get("action_id"), action

    now = tick + 10**9
    card._tick()
    assert action and card._acp_action_id == action["action_id"] and not completions and not card._state.arrived
    assert any(msg["values"][0] > 0 for _, _, _, msg in packets)

    # Compare integer milliseconds, as in Navi's wire freshness contract.
    def age_ms(packet):
        t, d, m, _ = packet
        return t // 10**6 - min(d, m) // 10**6

    for _, d, m, msg in packets:
        if any(msg["values"]):
            # A sink can receive this packet at any time up to its delivery TTL.
            assert msg["stamp_ms"] + msg["ttl_ms"] <= min(d, m) // 10**6 + 500
    expired_stops = [b for a, b in zip(packets, packets[1:]) if any(a[3]["values"]) and not any(b[3]["values"]) and age_ms(b) > 500]
    assert expired_stops, "expected the active action to brake on expiry"
    stop_ns = expired_stops[0][0]
    resumed = next((p for p in packets if p[0] > stop_ns and any(p[3]["values"])), None)
    assert resumed is not None and min(resumed[1:3]) > stop_ns, "resume requires new geometry and depth"
    assert not any(packets[-1][3]["values"])
