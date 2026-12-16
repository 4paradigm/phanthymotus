import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from plugins.avspeaker import Inputs, resolve
from plugins.avspeaker.fusion import Face, SpeakerFusion


class TestAVSpeaker(unittest.TestCase):
    @patch("plugins.avspeaker.time.time", return_value=100.)
    def test_playback_contract_and_threshold(self, clock):
        roles = resolve({"input_topics": ["/video", "/mic", "/level"], "input_bindings": {
            "/video": "image/jpeg", "/mic": "audio/pcm-16k", "/level": "data/json"}}, {})
        self.assertEqual(roles["reference"], "/level")
        for level, expected in ((0, False), (49.9, False), (50, True), (32768, True)):
            with self.subTest(level=level):
                data = Inputs(True)
                data.video = (100., b"frame")
                data.audio.append((100., bytes(3200)))
                payload = dict(schema="motus.playback_level/1", timestamp=100., rms_s16=level)
                data.receive("reference", SimpleNamespace(data=json.dumps(payload)))
                self.assertIs(data.pair(clock())[3], expected)

    @patch("plugins.avspeaker.time.time", return_value=100.)
    def test_invalid_reference_blocks_pairing(self, clock):
        data = Inputs(True)
        data.video = (100., b"frame")
        data.audio.append((100., bytes(3200)))
        valid = dict(schema="motus.playback_level/1", timestamp=100., rms_s16=0)
        for bad in ({"schema": "motus.playback_level/2"}, {"unit": "dBFS"},
                    {"unit": "normalized"}, {"timestamp": 100000}, {"timestamp": 99.5},
                    {"rms_s16": -1}, {"rms_s16": 32769}, {"rms_s16": True},
                    {"rms_s16": "50"}, {"rms_s16": float("nan")}):
            with self.subTest(bad=bad):
                data.receive("reference", SimpleNamespace(data=json.dumps(valid)))
                self.assertIsNotNone(data.pair(clock()))
                data.receive("reference", SimpleNamespace(data=json.dumps({**valid, **bad})))
                self.assertIsNone(data.pair(clock()))

    def test_unique_or_ambiguous(self):
        for moving, expected in [((True, False), "speaking"), ((True, True), "multiple_speakers"),
                                 ((False, False), "no_lip_evidence")]:
            fusion = SpeakerFusion()
            for i in range(12):
                faces = [Face(x, .4, .1, .04 + .08*(i%2)*moves)
                         for x, moves in zip((.2, .8), moving)]
                result = fusion.update(i/12, faces, "speech")
            self.assertEqual(result["reason"], expected)
            if expected == "speaking":
                self.assertEqual(result["x"], .2)
            self.assertIsNone(fusion.update(1., faces, "playback")["target"])
            self.assertIsNone(fusion.update(1.1, faces, "quiet")["target"])

    def test_sync(self):
        data = Inputs(True)
        data.video = (5., b"frame")
        data.audio.append((5., bytes(3200)))
        self.assertIsNone(data.pair(5.))
        data.levels.append((5., 120))
        self.assertTrue(data.pair(5.)[3])
        self.assertIsNone(data.pair(5.3))

    def test_ports(self):
        args = {"input_topics": ["/a", "/b"], "input_bindings": {
            "/a": "audio/pcm-16k", "/b": "image/jpeg"}}
        self.assertEqual(resolve(args, {}), {"audio": "/a", "video": "/b"})
        args["input_topics"].append("/c")
        with self.assertRaises(ValueError):
            resolve(args, {"/c": ["audio_msgs/msg/AudioChunk"]})
