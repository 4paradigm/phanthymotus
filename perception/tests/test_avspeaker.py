import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from plugins.avspeaker import Inputs, resolve
from plugins.avspeaker.fusion import Face, SpeakerFusion
from plugins.avspeaker.dialogue import TurnBinder


class TestAVSpeaker(unittest.TestCase):
    def test_restart_after_worker_error(self):
        from unittest.mock import Mock
        from plugins.avspeaker import AVSpeakerPlugin
        plugin = AVSpeakerPlugin({}, Mock())
        old = plugin.node = Mock()
        plugin.state = {"state": "error"}
        with patch.object(plugin, "_start") as start:
            plugin.dispatch("avspeaker", {"action": "start"})
            old.destroy_node.assert_called_once()
            start.assert_called_once()

    def test_pause_keeps_geometry_but_requires_new_lip_evidence(self):
        f = SpeakerFusion()
        def frame(i, voice):
            return f.update(i/10, [Face(.3, .4, .1, .05 + .08*(i%2))], voice)
        for i in range(8):
            before = frame(i, "speech")
        self.assertEqual(before["reason"], "speaking")
        for i in range(8, 19):
            self.assertIsNone(frame(i, "quiet")["target"])
        self.assertIsNone(frame(19, "speech")["target"])
        for i in range(20, 27):
            after = frame(i, "speech")
        self.assertEqual(after["target"], before["target"])
        for i in range(27, 51):
            frame(i, "quiet")
        for i in range(51, 59):
            final = frame(i, "speech")
        self.assertNotEqual(final["target"], before["target"])

    @patch("plugins.avspeaker.dialogue.time.time", return_value=100.)
    def test_mixed_turn_and_playback_never_claim_a_person(self, _):
        for reason, second, playback, expected in (
                ("speaking", 2, False, "ambiguous"), ("multiple_speakers", None, False, "ambiguous"),
                ("speaking", 1, True, "overlap"), ("playback", None, False, "overlap"),
                ("quiet", None, False, "unavailable")):
            binder = TurnBinder()
            for t, target, why in ((99.7, 1, "speaking"), (99.8, second, reason)):
                binder.receive(SimpleNamespace(data=json.dumps(dict(
                    schema="motus.visible_speaker/1", track_epoch="a"*32, timestamp=t,
                    reason=why, audio="speech", target=target, x=.4))))
            self.assertEqual(binder.bind(99., 100., "s", playback), {"state": expected})

    @patch("plugins.avspeaker.dialogue.time.time", return_value=100.)
    def test_restarts_and_invalid_frames(self, _):
        binder = TurnBinder()
        def receive(ts, epoch, x):
            binder.receive(SimpleNamespace(data=json.dumps(dict(
                schema="motus.visible_speaker/1", track_epoch=epoch*32, timestamp=ts,
                reason="speaking", audio="speech", target=1, x=x))))
        receive(99.62, "a", .2)
        receive(99.72, "b", .2)
        receive(99.81, "b", 1.5)
        receive(99.84, "b", True)
        receive(99.67, "a", .3)
        self.assertEqual(binder.bind(99., 100., "s", False)["state"], "unavailable")
        self.assertEqual(binder.bind(99., 100., "", False)["state"], "unavailable")
        self.assertEqual(binder.bind(99., 100., None, False)["state"], "unavailable")

    def test_worker_read_exact_merges_short_reads(self):
        import importlib.util
        from pathlib import Path
        spec = importlib.util.spec_from_file_location(
            "avspeaker_worker", Path(__file__).resolve().parents[1] / "plugins/avspeaker/worker.py")
        worker_mod = importlib.util.module_from_spec(spec)
        with patch.dict("sys.modules", {"fusion": __import__("plugins.avspeaker.fusion", fromlist=["*"])}):
            spec.loader.exec_module(worker_mod)
        chunks = iter([b"12", b"345", b"6"])
        stream = SimpleNamespace(read=lambda n: next(chunks, b""))
        self.assertEqual(worker_mod.read_exact(stream, 6), b"123456")
        self.assertIsNone(worker_mod.read_exact(stream, 2))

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
        from unittest.mock import Mock
        from plugins.avspeaker import AVSpeakerPlugin, PLAYBACK_SCHEMA
        args = {"input_topics": ["/a", "/b"], "input_bindings": {
            "/a": "audio/pcm-16k", "/b": "image/jpeg"}}
        self.assertEqual(resolve(args, {}), {"audio": "/a", "video": "/b"})
        args["input_topics"].append("/c")
        with self.assertRaises(ValueError):
            resolve(args, {"/c": ["audio_msgs/msg/AudioChunk"]})
        # Declaring schema on topic_in lets typed canvas bindings work with an empty ROS graph.
        tool = AVSpeakerPlugin({}, Mock()).get_tools()[0]
        self.assertEqual(
            tool["topic_in"][2],
            {"format": "data/json", "schema": PLAYBACK_SCHEMA, "desc": PLAYBACK_SCHEMA},
        )
        bound = {
            "input_topics": ["/video", "/mic", "/level"],
            "input_bindings": {
                "/video": {"format": "image/jpeg"},
                "/mic": {"format": "audio/pcm-16k"},
                "/level": {"format": "data/json", "schema": PLAYBACK_SCHEMA},
            },
        }
        self.assertEqual(resolve(bound, {}), {"video": "/video", "audio": "/mic", "reference": "/level"})
        # Missing topic from graph when input_bindings is empty must fail loudly.
        with self.assertRaises(ValueError):
            resolve({"input_topics": ["/video", "/mic", "/level"], "input_bindings": {}},
                    {"/video": ["sensor_msgs/msg/CompressedImage"], "/mic": ["audio_msgs/msg/AudioChunk"]})
        # Unrelated data/json schema must be rejected instead of bound as playback level.
        bad_schema = dict(bound, input_bindings={
            **bound["input_bindings"],
            "/level": {"format": "data/json", "schema": "motus.other/1"},
        })
        with self.assertRaises(ValueError):
            resolve(bad_schema, {"/level": ["std_msgs/msg/String"]})
