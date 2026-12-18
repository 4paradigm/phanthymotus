import json
import unittest
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import leg30


class WireTest(unittest.TestCase):
    def test_feedback(self):
        nodes = Mock(_String=NS)
        writer = leg30.LegOutput30(nodes, Mock(session="a" * 32))
        reader = leg30.LegInput30()
        stamp = NS(sec=1, nanosec=0)
        twist = NS(linear=NS(x=0.1, y=0), angular=NS(z=0))
        msg = NS(header=NS(frame_id="odom", stamp=stamp),
                 child_frame_id="base_link", twist=NS(twist=twist))
        with patch.object(leg30.time, "time_ns") as clock:
            for i in range(5):
                stamp.nanosec = i * 40_000_000
                clock.return_value = 10**9 + stamp.nanosec
                writer.record(msg, clock.return_value)
                wire = nodes.core.create_publisher.return_value.publish.call_args.args[0]
                payload = json.loads(wire.data)
                self.assertTrue(reader.accept(payload))
                self.assertEqual(reader.info()["ready"], i == 4)
            clock.return_value += 170_000_000
            self.assertFalse(reader.info()["ready"])
            self.assertFalse(reader.accept(payload))
            msg.child_frame_id = "unknown"
            writer.record(msg, clock.return_value)
            self.assertEqual(writer.info()["sent"], 5)
            self.assertEqual(writer.info()["errors"], 1)


if __name__ == "__main__":
    unittest.main()
