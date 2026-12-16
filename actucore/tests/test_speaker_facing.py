import json
from queue import Queue
import time
import unittest
from unittest.mock import Mock, patch

from plugins.speaker_facing import SpeakerFacingPlugin, validate


class TestFacing(unittest.TestCase):
    def setUp(self):
        clock = patch("plugins.speaker_facing.time.time", return_value=100.)
        self.clock = clock.start()
        self.addCleanup(clock.stop)
        self.p = SpeakerFacingPlugin({"allow_live": True}, Mock())
        self.p.node = Mock()
        self.p.live = True
        self.frames = []
        self.p.send = self.frames.append
        self.p.limit = .3
        self.results = Queue()
        self.p.callback = self.results.put

    def call(self, action, **args):
        return self.p.dispatch("facing", dict(action=action, **args))

    def live(self):
        return self.call("follow", dry_run=False, confirm_hardware=True)["action_id"]

    def event(self, **changes):
        self.clock.return_value += .08
        e = dict(schema="motus.visible_speaker/1", timestamp=time.time(), target=1,
                 audio="speech", x=.2, reason="speaking", reference=True)
        e.update(changes)
        self.p.receive(self.p.node, json.dumps(e))
        self.p.tick(self.p.node)

    def test_acp(self):
        schema = self.p.get_tools()[0]["inputSchema"]
        self.assertEqual(schema["x-completion"]["actions"], ["follow"])
        first = self.call("follow")["action_id"]
        self.assertIn("error", self.call("follow"))
        self.event()
        self.p.deadline = 0
        self.p.tick(self.p.node)
        self.call("cancel")
        done = self.results.get(timeout=2)
        self.assertEqual((done["action_id"], done["status"]), (first, "completed"))
        self.assertFalse(self.frames)
        second = self.call("follow")["action_id"]
        self.assertNotEqual(first, second)
        self.call("stop")
        self.assertEqual(self.results.get(timeout=2)["action_id"], second)

    def test_yaw_only_and_cancel(self):
        token = self.live()
        self.event()
        self.event()
        self.assertEqual(self.frames[-1]["schema"], "motus.control/1")
        self.assertEqual(self.frames[-1]["values"], [0]*5 + [.2])
        self.event(target=2, x=.8)
        self.assertEqual(self.frames[-1]["values"], [0]*6)
        self.event(target=2, x=.8)
        self.assertEqual(self.frames[-1]["values"], [0]*6)
        for _ in range(4):
            self.event(target=2, x=.8)
        self.assertLess(self.frames[-1]["values"][-1], 0)
        self.call("cancel")
        self.assertEqual(self.frames[-1]["values"], [0]*6)
        result = self.results.get(timeout=2)
        self.assertEqual((result["action_id"], result["status"]), (token, "failed"))
        self.assertEqual(result["result"]["reason"], "cancelled")

    def test_live_requires_confirmation_and_reference(self):
        self.p.allow_live = False
        self.assertIn("error", self.call("follow", dry_run=False, confirm_hardware=True))
        self.p.allow_live = True
        self.assertIn("error", self.call("follow", dry_run=False))
        self.live()
        self.event(reference=False)
        self.assertEqual(self.frames[-1]["values"], [0]*6)
        self.assertEqual(self.results.get(timeout=2)["result"]["reason"], "invalid_event")

    def test_watchdog(self):
        self.live()
        self.event()
        self.event()
        self.p.last_seen -= 2
        self.p.tick(self.p.node)
        self.assertEqual(self.frames[-1]["values"], [0]*6)
        self.assertEqual(self.results.get(timeout=2)["result"]["reason"], "stream_timeout")

    def test_rejects_wrong_actuator(self):
        with self.assertRaises(ValueError):
            validate({"control_interface": "motus.control/1", "mode": "joint_velocity"})
