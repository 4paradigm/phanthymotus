"""Start one VOP instance using the A3 chest RGB stream."""

import json
import time
import urllib.request

URL = "http://127.0.0.1:15720/mcp"
INPUT = "/agibot_a3/camera_chest_front_d457_rgb"
INSTANCE = "a3-d457-vop"


def request(method, params=None, *, timeout=4):
    payload = {"jsonrpc": "2.0", "id": 1, "method": method, "params": params or {}}
    req = urllib.request.Request(URL, json.dumps(payload).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as response:
        rpc = json.load(response)
    if "error" in rpc:
        raise RuntimeError(rpc["error"])
    return rpc["result"]


def vop(action):
    result = request("tools/call", {"name": "vop", "arguments": {
        "action": action, "instance_id": INSTANCE, "input_topic": INPUT}})
    return json.loads(result["content"][0]["text"])


def main():
    initial = vop("start")
    print("start", initial, flush=True)
    for _ in range(25):
        status = vop("info")
        instance = status.get("instances", {}).get(INSTANCE, {})
        if status["state"] == "error":
            raise RuntimeError(status.get("desc"))
        if instance.get("detect_count", 0) > 0:
            print("running", instance, flush=True)
            return
        time.sleep(1)
    raise RuntimeError("VOP did not process a D457 frame within 25 seconds")


if __name__ == "__main__":
    main()
