"""Start an ASR instance on a ROS 2 audio/pcm-16k topic."""

import argparse
import json
import time

from start_vop import request


def call(action, topic, instance):
    arguments = {"action": action, "instance_id": instance, "input_topic": topic}
    result = request("tools/call", {"name": "asr", "arguments": arguments},
                     timeout=22 if action == "start" else 4)
    return json.loads(result["content"][0]["text"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--topic", required=True, help="ROS 2 audio/pcm-16k topic")
    parser.add_argument("--instance", help="Instance identifier, defaults to the input topic")
    parser.add_argument("--stop", action="store_true")
    args = parser.parse_args()
    instance = args.instance or args.topic
    initial = call("stop" if args.stop else "start", args.topic, instance)
    print(initial, flush=True)
    if args.stop:
        return
    if initial["state"] == "error":
        raise RuntimeError(initial.get("message") or initial)
    deadline = time.monotonic() + 35
    while time.monotonic() < deadline:
        status = call("info", args.topic, instance)
        if status["state"] == "running":
            print(status, flush=True)
            return
        if status["state"] == "error":
            raise RuntimeError(status.get("desc") or status)
        time.sleep(1)
    raise TimeoutError(f"ASR instance {instance} did not start")


if __name__ == "__main__":
    main()
