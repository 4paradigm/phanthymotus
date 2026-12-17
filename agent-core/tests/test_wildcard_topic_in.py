"""Regression test: wildcard topic_in ('*') must not be overwritten by info() runtime topics."""

from __future__ import annotations

import asyncio
import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
import sys
import threading

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from api.mcp_manage import _ping_mcp_http


def test_ping_preserves_wildcard_topic_in_while_backfilling_fixed_tools():
    tools = [
        {
            "name": "recorder",
            "type": "processor",
            "multiInstance": False,
            "topic_in": [{"format": "*", "desc": "any ROS topic"}],
            "topic_out": [],
            "inputSchema": {
                "type": "object",
                "properties": {"action": {"type": "string", "enum": ["start", "stop", "info", "record"]}},
            },
        },
        {
            "name": "speaker",
            "type": "actuator",
            "multiInstance": False,
            "topic_in": [{"format": "audio/pcm-16k"}],
            "topic_out": [],
            "inputSchema": {
                "type": "object",
                "properties": {"action": {"type": "string", "enum": ["start", "stop", "info"]}},
            },
        },
    ]

    info_replies = {
        "recorder": {
            "state": "running",
            "topic_in": [
                {"topic": "/remote_control/mic", "ros_type": "audio_msgs/msg/AudioChunk"},
                {"topic": "/remote_control/image", "ros_type": "sensor_msgs/msg/CompressedImage"},
            ],
            "topic_out": [],
        },
        "speaker": {
            "state": "running",
            "topic_in": [{"topic": "/perception/tts", "format": "audio/pcm-16k"}],
            "topic_out": [],
        },
    }

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            return

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(length).decode())
            method = req.get("method")
            if method == "initialize":
                res = {"serverInfo": {"name": "mock-bundle"}}
            elif method == "tools/list":
                res = {"tools": tools}
            elif method == "tools/call":
                name = req["params"]["name"]
                res = {"content": [{"type": "text", "text": json.dumps(info_replies[name])}]}
            elif method == "resources/list":
                res = {"resources": []}
            else:
                res = {}
            body = json.dumps({"jsonrpc": "2.0", "id": req.get("id"), "result": res}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = HTTPServer(("127.0.0.1", 0), _Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        caps = asyncio.run(_ping_mcp_http(f"http://127.0.0.1:{port}/mcp"))
    finally:
        server.shutdown()
        server.server_close()

    by_name = {t["name"]: t for t in caps["tools"]}
    assert by_name["recorder"]["topic_in"] == [{"format": "*", "desc": "any ROS topic"}]
    assert by_name["speaker"]["topic_in"] == [{"topic": "/perception/tts", "format": "audio/pcm-16k"}]
