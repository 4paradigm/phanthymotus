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
        self.people = [{"keypoints": self.points}]

    def frame(self, **options):
        args = dict(rgb_ns=100000000, depth_ns=100000000, aligned=True,
                    intrinsics=(100, 100, 60, 40))
        args.update(options)
        k = args["intrinsics"]
        rgb = dict(id="cam", width=120, height=80,
                   K=[k[0], 0, k[2], 0, k[1], k[3], 0, 0, 1])
        stream = DepthStream("/depth", rgb, rgb, args["aligned"])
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
        self.people.append({"keypoints": [[x - 35, y, c] for x, y, c in self.points]})
        a, b = self.frame()["persons"]
        self.assertEqual(a["torso_center_m"], [0, 0, 2])
        self.assertEqual(a["facing"], "front")
        self.assertEqual(a["nearest_keypoint_index"], 9)
        self.assertAlmostEqual(a["nearest_keypoint_distance_m"], np.hypot(1, .3))
        self.assertAlmostEqual(b["torso_distance_m"], np.hypot(1, .35))

    def test_back(self):
        for i in (5, 11):
            self.points[i], self.points[i + 1] = self.points[i + 1], self.points[i]
        self.assertEqual(self.frame()["persons"][0]["facing"], "back")

    def test_side(self):
        self.depth[:, 69:72] = 1300
        self.depth[:, 49:52] = 2200
        self.assertEqual(self.frame()["persons"][0]["facing"], "side")

    def test_no_people(self):
        self.people.clear()
        self.assertEqual(self.frame(), {"state": "ok", "persons": []})

    def test_low_confidence_and_offscreen(self):
        for point in ([70, 30, .1], [-1, 30, .9], [120, 30, .9]):
            self.points[5] = point
            person = self.frame()["persons"][0]
            self.assertIsNone(person["torso_distance_m"])
            self.assertEqual(person["facing"], "unknown")

    def test_depth_holes_and_edges(self):
        for z in (0, 65535, 4500):
            self.depth[30, 70] = z
            self.assertIsNone(self.frame()["persons"][0]["torso_center_m"])
        self.depth.fill(0)
        self.assertIsNone(self.frame()["persons"][0]["nearest_keypoint_distance_m"])

    def test_reject_bad_pair(self):
        for options in (dict(aligned=False), dict(rgb_ns=None), dict(depth_ns=1),
                        dict(intrinsics=(0, 100, 60, 40))):
            self.assertNotEqual(self.frame(**options)["state"], "ok")
        self.depth = self.depth[:-1]
        self.assertEqual(self.frame()["state"], "invalid_depth")


def test_depth_wiring_requires_rgb():
    with pytest.raises(ValueError):
        input_pair({"input_topic": "/cam/depth"})
    assert input_pair({"input_topics": ["/d", "/rgb"], "camera_info": [
        {"topic": "/d", "format": "image/depth-zlib"}]}) == ("/rgb", "/d")


def test_depth_calibration_rejects_mismatches():
    rgb = dict(id="cam", width=120, height=80, K=[100, 0, 60, 0, 100, 40, 0, 0, 1])
    for updates, reason in [
        ({"D": [0.1, 0, 0, 0, 0]}, "distorted_image"),
        ({"id": "other"}, "camera_mismatch"),
        ({"width": 60}, "size_mismatch"),
        ({"vendor": {"registration_to_color": "unknown"}}, "unregistered"),
        ({"K": [200, 0, 60, 0, 100, 40, 0, 0, 1]}, "calibration_mismatch"),
    ]:
        stream = DepthStream("/d", rgb, {**rgb, **updates}, True)
        assert stream.state == reason


def test_extra_hand_keypoints_are_excluded_and_threshold_is_respected():
    from plugins.pose_depth import observe

    points = [[2, 2, .6]] * 59
    data = {"persons": [{"keypoints": points}]}
    depth = np.ones((6, 6))
    for threshold, expected in ((.5, [0, 0, 1]), (.7, None)):
        person = observe(data, depth, (10, 10, 2, 2), threshold)["persons"][0]
        assert person["keypoints_3d_m"] == [expected] * 17


def test_explicit_metadata_overrides_suffix_and_conflicting_clocks_fail():
    topics = {"input_topic": "/camera/depth",
              "camera_info": {"/camera/depth": {"format": "image/jpeg"}}}
    assert input_pair(topics) == ("/camera/depth", "")
    rgb = {"id": "head", "vendor": {"clock_id": "a"}}
    depth = {"id": "head", "vendor": {"clock_id": "b"}}
    assert DepthStream("/d", rgb, depth, True).state == "clock_mismatch"
