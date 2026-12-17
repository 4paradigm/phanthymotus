import json
from queue import Queue
import time
import unittest
from unittest.mock import Mock, patch

from plugins.speaker_facing import SpeakerFacingPlugin, validate


# Q1 loco_servo descriptor shape, phanthymotus-driver #833.
def descriptor():
    return dict(control_interface="motus.control/1", mode="twist", dof=6,
                joint_names="vx vy vz wx wy wz".split(), frame="base_link",
                units=dict(linear="m/s", angular="rad/s", time="s"),
                limits=dict(lower=[-.3, -.3, 0, 0, 0, -.3], upper=[.3, .3, 0, 0, 0, .3],
                            min_magnitude=[.2, .2, 0, 0, 0, .2], zero_immediate=True,
                            max_delta_per_step=[.2, .2, 1e-6, 1e-6, 1e-6, .2]),
                rate=dict(max_hz=20, expected_hz=10, watchdog_ms=500,
                          max_command_ttl_ms=500, max_obs_age_ms=600), force_torque=None)


class TestFacing(unittest.TestCase):
    def setUp(self):
        clock = patch("plugins.speaker_facing.time.time", return_value=100.)
        self.clock = clock.start()
        self.addCleanup(clock.stop)
        self.p = SpeakerFacingPlugin({}, Mock())
        with patch.dict("sys.modules", {m: Mock() for m in ("rclpy.node", "rclpy.qos", "std_msgs.msg")}):
            self.p._connect(dict(input_topic="/test", control_interface=descriptor()))
        self.results = Queue()
        self.p.callback = self.results.put

    def call(self, action, **args):
        return self.p.dispatch("facing", dict(action=action, **args))

    def start(self):
        return self.call("follow")["action_id"]

    def event(self, **changes):
        self.clock.return_value += .08
        e = dict(schema="motus.visible_speaker/1", timestamp=time.time(), target=1,
                 audio="speech", x=.2, reason="speaking", reference=True)
        e.update(changes)
        self.p.receive(self.p.node, json.dumps(e))
        self.p.tick(self.p.node)

    def info_yaw(self):
        return self.call("info")["proposed_yaw_rad_s"]

    def test_dry_run_rejects_live(self):
        self.assertIn("error", self.call("follow", dry_run=False))
        self.assertIn("error", self.call("follow", dry_run=False, confirm_hardware=True))

    def test_acp(self):
        tool = self.p.get_tools()[0]
        self.assertEqual(tool["topic_in"][0]["schema"], "motus.visible_speaker/1")
        schema = tool["inputSchema"]
        self.assertEqual(schema["x-completion"]["actions"], ["follow"])
        first = self.start()
        self.assertIn("error", self.call("follow"))
        self.event()
        self.assertEqual(self.info_yaw(), 0.)  # First frame only anchors the target.
        self.p.deadline = 0
        self.p.tick(self.p.node)
        self.call("cancel")
        done = self.results.get(timeout=2)
        self.assertEqual((done["action_id"], done["status"]), (first, "completed"))
        self.assertTrue(done["result"]["dry_run"])
        second = self.call("follow")["action_id"]
        self.assertNotEqual(first, second)
        with patch("plugins.speaker_facing.threading.Thread") as thread_cls:
            self.call("stop")
            thread_cls.assert_called_once()
            self.assertIs(thread_cls.call_args.kwargs.get("daemon"), True)

    def test_yaw_only_and_cancel(self):
        self.start()
        self.event()
        self.event()
        self.assertAlmostEqual(self.info_yaw(), .2)
        self.event(target=2, x=.8)
        self.assertEqual(self.info_yaw(), 0.)  # Switching holds while evidence is thin.
        self.event(target=2, x=.8)
        self.assertEqual(self.info_yaw(), 0.)
        for _ in range(4):
            self.event(target=2, x=.8)
        self.assertLess(self.info_yaw(), 0)
        self.call("cancel")
        self.assertEqual(self.info_yaw(), 0.)
        result = self.results.get(timeout=2)
        self.assertEqual(result["result"]["reason"], "cancelled")

    def test_watchdog(self):
        self.start()
        self.event()
        self.event()
        self.p.last_seen -= 2
        self.p.tick(self.p.node)
        self.assertEqual(self.info_yaw(), 0.)
        self.assertEqual(self.results.get(timeout=2)["result"]["reason"], "stream_timeout")

    def test_negotiation(self):
        d = descriptor()
        self.assertEqual(validate(d), (.3, .2, .04, 200, .25))
        d["rate"].pop("max_command_ttl_ms")
        d["rate"]["watchdog_ms"] = 170
        d["limits"]["min_magnitude"][5] = .01
        d["limits"]["max_delta_per_step"][5] = .03
        self.assertEqual(validate(d), (.3, .01, .03, 170, .25))
        # Optional max_delta_per_step omitted or None defaults to the card cap;
        # max_hz omitted or None keeps the card's own 10 Hz pace.
        omitted = descriptor()
        omitted["limits"].pop("max_delta_per_step")
        omitted["rate"].pop("max_hz")
        omitted["limits"]["min_magnitude"][5] = .01
        self.assertEqual(validate(omitted), (.3, .01, .04, 200, .25))
        explicit_none = descriptor()
        explicit_none["limits"]["max_delta_per_step"] = None
        explicit_none["rate"]["max_hz"] = None
        explicit_none["limits"]["min_magnitude"][5] = .01
        self.assertEqual(validate(explicit_none), (.3, .01, .04, 200, .25))
        bad_step = descriptor()
        bad_step["limits"]["max_delta_per_step"] = [1, 2]
        with self.assertRaisesRegex(ValueError, "max_delta_per_step"):
            validate(bad_step)
        # A stricter rate is adopted, not rejected — ttl is computed at the
        # adopted pace so a command never outlives a period at that rate.
        d["rate"].update(max_hz=5, watchdog_ms=900)
        self.assertEqual(validate(d), (.3, .01, .03, 200, .25))
        # The watchdog must outlast one period at the adopted rate; below that
        # the driver stops executing between commands and the stream starves.
        d["rate"]["watchdog_ms"] = 150
        with self.assertRaisesRegex(ValueError, "watchdog_ms=150"):
            validate(d)
        d["rate"].update(max_hz=10, watchdog_ms=100)
        self.assertEqual(validate(d), (.3, .01, .03, 100, .25))
        d["rate"].update(max_hz=0, watchdog_ms=500)
        with self.assertRaisesRegex(ValueError, "max_hz=0"):
            validate(d)

    def test_late_or_malformed_input_never_refreshes_watchdog(self):
        token = self.start()
        self.event()
        self.event()
        before = self.p.last_seen
        self.event(timestamp=100.15)
        self.clock.return_value += .5
        self.event(timestamp=100.17)
        self.assertEqual(self.info_yaw(), 0.)
        self.p.receive(self.p.node, "{")
        self.assertEqual(self.p.last_seen, before)
        self.assertEqual(self.p.action_id, token)
        self.event()
        self.event()
        self.assertGreater(self.info_yaw(), 0)

    def test_rejects_wrong_actuator(self):
        with self.assertRaises(ValueError):
            validate({"control_interface": "motus.control/1", "mode": "joint_velocity"})
