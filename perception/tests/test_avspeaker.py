import unittest

from plugins.avspeaker import Inputs, resolve
from plugins.avspeaker.fusion import Face, SpeakerFusion


class TestAVSpeaker(unittest.TestCase):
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
