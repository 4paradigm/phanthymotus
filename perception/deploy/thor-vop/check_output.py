"""Verify VOP publishes actual inference results on the D457 objects topic."""

import json
import time

import rclpy
from rclpy.qos import qos_profile_sensor_data
from std_msgs.msg import String

TOPIC = "/agibot_a3/camera_chest_front_d457_rgb/objects"


def main():
    results = []

    def receive(message):
        document = json.loads(message.data)
        results.append((document["count"], document.get("latency_ms"),
                        [item["name"] for item in document["objects"]]))

    rclpy.init()
    node = rclpy.create_node("a3_d457_vop_output_check")
    subscription = node.create_subscription(String, TOPIC, receive, qos_profile_sensor_data)
    try:
        end = time.monotonic() + 8
        while time.monotonic() < end:
            rclpy.spin_once(node, timeout_sec=0.2)
        if not results:
            raise RuntimeError(f"No messages received from {TOPIC}")
        print(f"{TOPIC} messages={len(results)}", flush=True)
        first_detection = next((result for result in results if result[0]), results[0])
        print(f"count={first_detection[0]} latency_ms={first_detection[1]} "
              f"classes={first_detection[2]}", flush=True)
    finally:
        node.destroy_subscription(subscription)
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
