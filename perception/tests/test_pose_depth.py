"""Synthetic pairs only. No camera, ROS or model required."""

import json
import unittest

import zlib
from types import SimpleNamespace

import numpy as np
import pytest

from plugins.pose_depth import DepthStream, input_pair


class PoseDepthTest(unittest.TestCase):
    def setUp(self):
        self.depth = np.full((80, 120), 2000, np.uint16)
        self.points = [[0, 0, 0] for _ in range(17)]
        for i, x, y in [(5, 70, 30), (6, 50, 30), (11, 70, 50), (12, 50, 50)]:
            self.points[i] = [x, y, .9]
        self.people = [{"keypoints": self.points, "bbox": [40, 0, 80, 80]}]

    def frame(self, **options):
        args = dict(rgb_ns=100000000, depth_ns=100000000,
                    intrinsics=(100, 100, 60, 40))
        args.update(options)
        k = args["intrinsics"]
        rgb = dict(id="cam", width=120, height=80,
                   K=[k[0], 0, k[2], 0, k[1], k[3], 0, 0, 1])
        depth = dict(rgb, vendor={"registration_to_color": "registered"})
        stream = DepthStream("/depth", rgb, depth)
        stamp = SimpleNamespace(sec=0, nanosec=args["depth_ns"])
        stream.push(SimpleNamespace(header=SimpleNamespace(stamp=stamp),
                                    data=zlib.compress(self.depth.tobytes())))
        result = {"image_size": [120, 80], "persons": [p.copy() for p in self.people]}
        stream.enrich(result, args["rgb_ns"], .5)
        result = {"state": result["depth"]["state"], "persons": result["persons"]}
        json.dumps(result, allow_nan=False)
        return result

    def test_two_people_and_wrist(self):
        self.points[9] = [30, 40, .9]
        self.depth[:, :40] = 1000
        self.people.append({"keypoints": [[x - 35, y, c] for x, y, c in self.points],
                            "bbox": [5, 0, 45, 80]})
        a, b = self.frame()["persons"]
        self.assertEqual(a["position_3d_m"], [0, 0, 2])
        self.assertEqual(b["position_3d_m"], [-.35, 0, 1])
        self.assertEqual(set(a) - set(self.people[0]),
                         {"position_3d_m", "keypoints_3d_m", "keypoint_distances_m"})
        self.assertEqual(a["keypoints_3d_m"][9], [-.3, 0, -1])
        self.assertAlmostEqual(a["keypoint_distances_m"][9], np.hypot(1, .3))
        self.assertAlmostEqual(a["keypoint_distances_m"][5], np.hypot(.2, .2))
        np.testing.assert_allclose(b["keypoints_3d_m"][6], [-.1, -.1, 0])
        self.assertAlmostEqual(b["keypoint_distances_m"][6], np.hypot(.1, .1))

    def test_same_pose_at_two_ranges_has_the_same_offsets_and_distances(self):
        # Move from Z=2 to Z=1. The same lateral offset occupies twice as many pixels.
        self.points[10] = [80, 55, .9]
        far = self.frame()["persons"][0]
        self.depth.fill(1000)
        self.points[10] = [100, 70, .9]
        near = self.frame()["persons"][0]
        self.assertEqual(far["position_3d_m"][2], 2)
        self.assertEqual(near["position_3d_m"][2], 1)
        for person in (far, near):
            np.testing.assert_allclose(person["keypoints_3d_m"][10], [.4, .3, 0])
            self.assertAlmostEqual(person["keypoint_distances_m"][10], .5)

    def test_no_people(self):
        self.people.clear()
        self.assertEqual(self.frame(), {"state": "ok", "persons": []})

    def test_low_confidence_and_offscreen(self):
        for point in ([70, 30, .1], [-1, 30, .9], [120, 30, .9]):
            self.points[5] = point
            person = self.frame()["persons"][0]
            self.assertIsNone(person["keypoints_3d_m"][5])
            self.assertIsNone(person["keypoint_distances_m"][5])
            self.assertEqual(person["keypoints_3d_m"][6], [-.2, -.2, 0])

    def test_depth_holes_and_edges(self):
        for z in (0, 65535, 4500):
            self.depth[30, 70] = z
            person = self.frame()["persons"][0]
            self.assertIsNone(person["keypoints_3d_m"][5])
            self.assertIsNone(person["keypoint_distances_m"][5])
            self.assertIsNotNone(person["keypoint_distances_m"][6])
        self.depth.fill(0)
        person = self.frame()["persons"][0]
        self.assertIsNone(person["position_3d_m"])
        self.assertEqual(person["keypoints_3d_m"], [None] * 17)
        self.assertEqual(person["keypoint_distances_m"], [None] * 17)

    def test_capture_window_includes_both_50ms_boundaries(self):
        # The depth frame is stamped at 100 ms. RGB can arrive on either side.
        for ns in (50_000_000, 150_000_000):
            self.assertEqual(self.frame(rgb_ns=ns)["state"], "ok")
        for ns in (49_999_999, 150_000_001):
            self.assertEqual(self.frame(rgb_ns=ns)["state"], "unsynchronized")

    def test_reject_bad_pair(self):
        self.assertEqual(self.frame(rgb_ns=None)["state"], "missing_source_time")
        self.assertEqual(self.frame(depth_ns=1)["state"], "unsynchronized")
        self.assertEqual(self.frame(intrinsics=(0, 100, 60, 40))["state"], "invalid_calibration")
        self.depth = self.depth[:-1]
        self.assertEqual(self.frame()["state"], "invalid_depth")


def test_depth_wiring_requires_rgb():
    with pytest.raises(ValueError):
        input_pair({"input_topic": "/cam/depth"})
    assert input_pair({"input_topics": ["/d", "/rgb"], "camera_info": [
        {"topic": "/d", "format": "image/depth-zlib"}]}) == ("/rgb", "/d")


def test_depth_calibration_rejects_mismatches():
    rgb = dict(id="cam", width=120, height=80, K=[100, 0, 60, 0, 100, 40, 0, 0, 1])
    depth = dict(rgb, vendor={"registration_to_color": "registered"})
    assert DepthStream("/d", rgb, rgb).state == "unregistered"
    for updates, reason in [
        ({"D": [0.1, 0, 0, 0, 0]}, "distorted_image"),
        ({"id": "other"}, "camera_mismatch"),
        ({"width": 60}, "calibration_mismatch"),
        ({"vendor": {"registration_to_color": "unknown"}}, "unregistered"),
        ({"K": [200, 0, 60, 0, 100, 40, 0, 0, 1]}, "calibration_mismatch"),
    ]:
        stream = DepthStream("/d", rgb, {**depth, **updates})
        assert stream.state == reason


def _scaled_pair():
    rgb = dict(id="head", width=1920, height=1080,
               K=[1200, 0, 960, 0, 1125, 540, 0, 0, 1])
    depth = dict(id="head", width=640, height=480,
                 K=[400, 0, 320, 0, 500, 240, 0, 0, 1],
                 vendor={"registration_to_color": "registered"})
    return rgb, depth


def test_registered_resize_samples_native_depth_and_preserves_rgb_points():
    rgb, depth = _scaled_pair()
    stream = DepthStream("/depth", rgb, depth)
    assert stream.state == "ready"
    # A non-central wrist, with background everywhere but its 3x3 depth patch.
    raw = np.full((480, 640), 3000, dtype="<u2")
    points = [[0, 0, 0]] * 17
    points[9] = [1260, 765, .9]  # maps to (420, 340) with independent x and y scales
    points[10] = [1920, 540, .9]
    before = np.array(points)
    for sec, mm in enumerate((1800, 1400, 1800), 1):
        raw[339:342, 419:422] = mm
        header = SimpleNamespace(stamp=SimpleNamespace(sec=sec, nanosec=0))
        stream.push(SimpleNamespace(header=header, data=zlib.compress(raw.tobytes())))
        frame = {"image_size": [1920, 1080], "persons": [
            {"keypoints": points, "bbox": [720, 180, 1200, 900]}]}
        stream.enrich(frame, sec * 1_000_000_000, .5)
        assert frame["depth"]["state"] == "ok"
        person = frame["persons"][0]
        xyz = person["keypoints_3d_m"]
        expected = np.array([.25, .2, 1.]) * mm / 1000 - [0, 0, 3]
        np.testing.assert_allclose(xyz[9], expected, atol=1e-6)
        assert person["keypoint_distances_m"][9] == pytest.approx(np.linalg.norm(expected))
        assert xyz[10] is None
        np.testing.assert_array_equal(person["keypoints"], before)
        assert frame["image_size"] == [1920, 1080]
    wrong_rgb = {"image_size": [640, 480], "persons": []}
    stream.enrich(wrong_rgb, 3_000_000_000, .5)
    assert wrong_rgb["depth"]["state"] == "size_mismatch"


def test_resize_requires_explicit_registration_and_both_scaled_intrinsics():
    rgb, depth = _scaled_pair()
    for a, b, reason in [
        (rgb, dict(depth, vendor={}), "unregistered"),
        (rgb, dict(depth, vendor={"registration_to_color": "unknown"}), "unregistered"),
        (rgb, dict(depth, id="other"), "camera_mismatch"),
        (dict(rgb, K=None), depth, "invalid_calibration"),
        (rgb, dict(depth, K=None), "invalid_calibration"),
        (rgb, dict(depth, width=0), "invalid_calibration"),
        (rgb, dict(depth, K=rgb["K"]), "calibration_mismatch"),
        (rgb, dict(depth, K=[400, 0, 319, 0, 500, 240, 0, 0, 1]), "calibration_mismatch"),
    ]:
        assert DepthStream("/depth", a, b).state == reason


def test_extra_hand_keypoints_are_excluded_and_threshold_is_respected():
    from plugins.pose_depth import observe

    points = [[2, 2, .6]] * 59
    data = {"persons": [{"keypoints": points, "bbox": [0, 0, 4, 4]}]}
    depth = np.ones((6, 6))
    for threshold, expected in ((.5, [0, 0, 0]), (.7, None)):
        person = observe(data, depth, (10, 10, 2, 2), threshold)["persons"][0]
        assert person["keypoints_3d_m"] == [expected] * 17
        assert person["keypoint_distances_m"] == [0 if expected is not None else None] * 17


def test_explicit_metadata_overrides_suffix():
    topics = {"input_topic": "/camera/depth",
              "camera_info": {"/camera/depth": {"format": "image/jpeg"}}}
    assert input_pair(topics) == ("/camera/depth", "")


def test_inherited_visual_depth_cannot_enable_metric_pose_even_with_registration_flag():
    from plugins.camera_info import SCHEMA, inherit

    rgb, _ = _scaled_pair()
    rgb.update(schema=SCHEMA, format="image/jpeg", source="derived-from-K",
               vendor={"registration_to_color": "registered"})
    # visual_depth carries the upstream vendor fields even on a renamed topic.
    depth, = inherit(rgb, topic="/custom/z", fmt="image/depth-zlib",
                     stage="perception/visual_depth")
    stream = DepthStream("/custom/z", rgb, depth)
    frame = {"image_size": [1920, 1080], "persons": [{"keypoints": []}]}
    stream.enrich(frame, 1, .5)
    assert frame["depth"]["state"] == "unverified_depth"
    assert "keypoints_3d_m" not in frame["persons"][0]


def test_whole_pixel_dimensions_are_normalised_before_decode():
    rgb, depth = _scaled_pair()
    stream = DepthStream("/d", dict(rgb, height=1080.0), dict(depth, width=640.0))
    assert stream.state == "ready"
    assert all(type(v) is int for v in stream.rgb_size + stream.depth_size)
    for width in (None, True, 640.5, "640", float("inf")):
        assert DepthStream("/d", rgb, dict(depth, width=width)).state == "invalid_calibration"


def test_reused_depth_capture_decodes_once_and_bad_successor_does_not_use_cache(monkeypatch):
    from plugins.measure import geometry

    decode = geometry.decode
    calls = []

    def counted(*args):
        calls.append(1)
        return decode(*args)

    monkeypatch.setattr(geometry, "decode", counted)
    stream = DepthStream("/d", *_scaled_pair())
    header = SimpleNamespace(stamp=SimpleNamespace(sec=1, nanosec=0))
    stream.push(SimpleNamespace(header=header, data=zlib.compress(bytes(640 * 480 * 2))))
    frame = {"image_size": [1920, 1080], "persons": []}
    for stamp in (1_000_000_000, 1_040_000_000):
        stream.enrich(frame, stamp, .5)
        assert frame["depth"]["state"] == "ok"
    assert len(calls) == 1
    header = SimpleNamespace(stamp=SimpleNamespace(sec=2, nanosec=0))
    stream.push(SimpleNamespace(header=header, data=b"bad"))
    stream.enrich(frame, 2_000_000_000, .5)
    assert frame["depth"]["state"] == "invalid_depth"
    assert len(calls) == 2
