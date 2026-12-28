"""One current JPEG (or a confined caller snapshot) and its calibration per run."""
from __future__ import annotations

import math
import tempfile
from pathlib import Path

from rclpy.node import Node
from sensor_msgs.msg import CompressedImage

from plugins.camera_info import for_topic
from plugins.image_input import BadInput, check_under_roots
from utils.latest_frame import LatestFrame
from utils.qos import CAMERA_QOS
from utils.ros_lifecycle import dispose_node
from utils.solver_runtime import SolverCard


class SolverRunnerPlugin(SolverCard):
    KIND = "perception"
    ACTIONS = tuple(a for a in SolverCard.ACTIONS if a != "stop")
    EXTRA_INPUTS = {
        "frame": {"type": "object", "description": "Latest snapshot with path and camera metadata"},
        "input_topic": {"type": "string", "description": "Live JPEG topic instead of a snapshot"},
        "calibration": {"type": "object"}, "camera_info": {"type": "object"},
    }

    def _snapshot(self, topic: str, path: Path) -> dict:
        if not isinstance(topic, str) or not topic.startswith("/"):
            raise ValueError("supply frame.path or an absolute JPEG input_topic")
        node = Node("solver_snapshot")
        frames = LatestFrame()
        try:
            node.create_subscription(CompressedImage, topic, frames.push, CAMERA_QOS)
            self.executor.add_node(node)
            msg = frames.pop(timeout=2.0)
            if msg is None or not msg.data:
                raise ValueError("no fresh camera frame")
            path.write_bytes(bytes(msg.data))
            stamp = msg.header.stamp
            return {"path": str(path), "topic": topic, "frame_id": msg.header.frame_id,
                    "stamp": {"sec": stamp.sec, "nanosec": stamp.nanosec}}
        finally:
            frames.close()
            dispose_node(self.executor, node)

    def run(self, solver: str, args: dict) -> dict:
        topic = args.get("input_topic", self.cfg.get("input_topic"))
        calibration = args.get("calibration") or for_topic(args.get("camera_info"), topic)
        if not isinstance(calibration, dict) or not calibration:
            raise ValueError("camera calibration required")
        with tempfile.TemporaryDirectory() as tmp:
            if "frame" in args:
                frame = dict(args["frame"])
                for key in ("path", "depth_path"):
                    if key == "depth_path" and frame.get(key) is None:
                        continue
                    try:
                        path = check_under_roots(frame[key], self.cfg)
                    except BadInput as exc:
                        raise ValueError(exc.detail) from exc
                    if not Path(path).is_file():
                        raise ValueError(f"missing camera snapshot: {key}")
                    frame[key] = path
            else:
                frame = self._snapshot(topic, Path(tmp) / "frame.jpg")
            inputs = {**args.get("inputs", {}), "frame": frame, "calibration": calibration}
            response = self.runtime.execute("run", solver, inputs=inputs)
        result = response["result"]
        pose, confidence = result.get("target_pose"), result.get("confidence")
        # A v3 scene scan may legitimately find no safe pick or free slot. Never
        # manufacture a pose to satisfy the normal positive detection contract.
        if (solver == "tron2_bottle_locator" and pose is None and type(confidence) in (int, float)
                and confidence == 0 and isinstance(result.get("candidates"), list)
                and result.get("status") in ("no_target", "blocked", "no_slot", "not_verified")):
            return response
        if (not isinstance(pose, list) or len(pose) not in (3, 6, 7)
                or not all(type(v) in (int, float) and math.isfinite(v) for v in pose)
                or type(confidence) not in (int, float) or not 0 <= confidence <= 1):
            raise ValueError("expected target_pose [xyz, optional rpy or quaternion] and confidence in [0,1]")
        return response
