"""Cloud wire contract with fixtures and private loopback transport tests.

The cases worth pinning:

  schema      an endpoint speaking a different version is refused at the
              handshake, before anything moves
  timestamps  `t_capture_ms` is the observation's, not the send time — passing
              the latter silently disables the server's RTC alignment
  ordering    a reply that does not match the request is dropped, because a
              chunk from an older observation cannot be told apart once applied
  failure     a timeout raises rather than retries: the receiver's watchdog
              holding the arm beats a staler chunk arriving late

Run: cd actucore && PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest tests/test_vla_cloud_provider.py -q
"""

from __future__ import annotations

import base64
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
import json
import pathlib
import shutil
import socket
import ssl
import subprocess
import sys
import threading
import time
import types
from unittest.mock import Mock
import zlib

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from plugins.vla.providers import vla_cloud as cloud  # noqa: E402
from plugins.vla.providers.vla_cloud import SCHEMA, VLACloudProvider  # noqa: E402


CAPABILITIES = {
    "schema": SCHEMA,
    "model": "pi05@2026-02-01",
    "action_dim": 14,
    "chunk_size": 50,
    "control_hz": 30,
    "needs_state": True,
    "n_cameras": 2,
    "image_size": 224,
    "supports_rtc": True,
}


class FakeHTTP:
    """Records requests and replays canned responses."""

    def __init__(self, responses=None, error=None):
        self.requests = []
        self._responses = dict(responses or {})
        self._error = error

    def __call__(self, request, flight):
        self.requests.append((request, flight))
        if self._error is not None:
            raise self._error
        body = self._responses.get(request.selector, {})
        return body(request) if callable(body) else body

    def payload(self, index=-1):
        request = self.requests[index][0]
        return json.loads(request.data.decode())


@pytest.fixture
def http(monkeypatch):
    fake = FakeHTTP()
    monkeypatch.setattr(VLACloudProvider, "_exchange", fake)
    return fake


def make_provider(**config):
    base = {"endpoint": "https://vla.internal:8443", "api_key": "k",
            "cloud_model_name": "pi05", "timeout_ms": 150}
    base.update(config)
    return VLACloudProvider({}, base)


def _observation(**overrides):
    base = dict(images={"main": b"jpegbytes"}, state=[0.0] * 14,
                prompt="pick it up", t_capture_ms=1_700_000_000_000)
    base.update(overrides)
    return types.SimpleNamespace(**base)


# ── configuration ────────────────────────────────────────────────────────────

def test_an_endpoint_is_required():
    """The robot does not host the model; without an address there is nothing."""
    with pytest.raises(ValueError) as excinfo:
        VLACloudProvider({}, {})
    assert "endpoint" in str(excinfo.value)


def test_configuration_is_just_address_key_model():
    provider = make_provider()
    assert provider._endpoint == "https://vla.internal:8443"
    assert provider._model == "pi05"


@pytest.mark.parametrize("name, limit", [("upload_max_width", 4096), ("upload_jpeg_quality", 95)])
def test_upload_options_require_bounded_integers(name, limit):
    make_provider(**{name: limit})
    for invalid in (-1, limit + 1, True, False, 1.0, float("inf"), float("nan"), "1", None):
        with pytest.raises(ValueError, match=name):
            make_provider(**{name: invalid})


# ── the handshake ────────────────────────────────────────────────────────────

def test_capabilities_come_from_the_endpoint(http):
    http._responses["/capabilities"] = CAPABILITIES
    assert make_provider().capabilities()["action_dim"] == 14


def test_a_different_schema_version_is_refused(http):
    """A changed action width read as a version difference moves an arm wrongly."""
    http._responses["/capabilities"] = {**CAPABILITIES, "schema": "motus.vla/2"}

    with pytest.raises(RuntimeError) as excinfo:
        make_provider().capabilities()

    assert "motus.vla/2" in str(excinfo.value)


def test_the_handshake_happens_once(http):
    """The server pins a session to a checkpoint, so the answer cannot change."""
    http._responses["/capabilities"] = CAPABILITIES
    provider = make_provider()
    provider.capabilities()
    provider.capabilities()
    assert len(http.requests) == 1


def test_the_key_travels_as_a_bearer_token(http):
    http._responses["/capabilities"] = CAPABILITIES
    make_provider().capabilities()
    assert http.requests[0][0].headers["Authorization"] == "Bearer k"


def test_no_key_configured_sends_no_header(http):
    http._responses["/capabilities"] = CAPABILITIES
    make_provider(api_key="").capabilities()
    assert "Authorization" not in http.requests[0][0].headers


# ── what goes on the wire ────────────────────────────────────────────────────

def test_the_request_carries_the_observations_own_timestamp(http):
    """Sending now() instead silently disables the server's RTC alignment."""
    http._responses["/infer"] = lambda req: {"seq": 1, "actions": [[0.0] * 14]}

    make_provider().infer(_observation())

    payload = http.payload()
    assert payload["t_capture_ms"] == 1_700_000_000_000
    assert payload["schema"] == SCHEMA
    assert payload["prompt"] == "pick it up"
    assert payload["model"] == "pi05"


def test_already_encoded_frames_are_not_re_encoded(http):
    """The card's input is a video/mjpeg topic; re-encoding costs quality."""
    http._responses["/infer"] = lambda req: {"seq": 1, "actions": [[0.0] * 14]}

    make_provider().infer(_observation(images={"main": b"jpegbytes"}))

    assert base64.b64decode(http.payload()["images"]["main"]) == b"jpegbytes"


@pytest.mark.parametrize("fmt, width, quality, size", [
    ("JPEG", 0, 0, None), ("JPEG", 200, 0, None), ("JPEG", 157, 0, None),
    ("JPEG", 0, 44, (157, 67)), ("JPEG", 63, 0, (63, 27)), ("JPEG", 1, 95, (1, 1)),
    ("PNG", 63, 44, (63, 27)),
])
def test_rgb_upload_preserves_depth_and_only_encodes_when_needed(http, fmt, width, quality, size):
    from PIL import Image

    source = BytesIO()
    Image.linear_gradient("L").resize((157, 67)).convert("RGB").save(source, fmt, quality=93)
    depth = zlib.compress(b"\x10\x00" * 4)
    formats = {"rgb": "image/jpeg", "d": "image/depth-zlib"}
    http._responses["/capabilities"] = dict(CAPABILITIES, camera_formats=formats)
    http._responses["/infer"] = {"actions": [[0.0] * 14]}
    provider = make_provider(upload_max_width=width, upload_jpeg_quality=quality)
    provider.capabilities()
    provider.infer(_observation(images={"rgb": source.getvalue(), "d": depth}, depth_bytes={"d": 8}))
    images = http.payload()["images"]
    assert base64.b64decode(images["d"]) == depth
    expected = source
    if size:
        expected = BytesIO()
        with Image.open(source) as frame:
            frame.resize(size, Image.Resampling.BILINEAR).save(expected, "JPEG", quality=quality or 75)
    assert base64.b64decode(images["rgb"]) == expected.getvalue()


def test_rgb_upload_keeps_opencv_array_colors(http):
    import numpy as np
    from PIL import Image

    http._responses["/infer"] = {"actions": [[0.0] * 14]}
    bgr = np.full((8, 16, 3), (0, 0, 255), dtype=np.uint8)
    make_provider(upload_max_width=8).infer(_observation(images={"main": bgr}))
    with Image.open(BytesIO(base64.b64decode(http.payload()["images"]["main"]))) as frame:
        assert frame.size == (8, 4) and frame.getpixel((0, 0)) == pytest.approx((255, 0, 0), abs=2)


def test_depth_sizes_follow_bound_ports_not_camera_order_or_rgb_size(http):
    from test_vla_card import _Graph, make_card

    fmt = "image/depth-zlib"
    wires = [dict(topic=topic, format=fmt, camera_info=dict(schema="motus.camera/1", topic=topic, id=key,
                                                          width=w, height=h))
             for topic, key, w, h in [("/a", "wide", 848, 480), ("/b", "legacy", None, None)]]
    graph = _Graph({wire["topic"]: ["sensor_msgs/msg/CompressedImage"] for wire in wires})
    http._responses["/capabilities"] = dict(CAPABILITIES, camera_keys=["legacy", "wide"], needs_state=False,
                                           camera_formats={"wide": fmt, "legacy": fmt})
    http._responses["/infer"] = {"actions": [[0.0] * 14]}
    provider = make_provider()
    card = make_card(provider="vla_cloud")
    card._capabilities = provider.capabilities()
    card._binding, reason = card._bind_inputs(graph, ["/a", "/b"], card._capabilities, wires)
    assert not reason, reason
    raw = b"\xe8\x03" * (848 * 480)
    wide, legacy = zlib.compress(raw), zlib.compress(bytes(640 * 480 * 2))
    for _, topic, callback, _ in graph.subscribed:
        assert callback(types.SimpleNamespace(data=wide if topic == "/a" else legacy))
    obs = card.observation()
    provider.infer(obs)
    assert {key: base64.b64decode(data) for key, data in http.payload()["images"].items()} == {
        "wide": wide, "legacy": legacy}
    assert "depth_bytes" not in http.payload()
    for invalid in (legacy, zlib.compress(raw + b"x"), wide[:-1], wide + b"trailing"):
        obs.images["wide"] = invalid
        with pytest.raises(ValueError, match="complete image/depth-zlib"):
            provider.infer(obs)
    assert len(http.requests) == 2  # No invalid frame reached /infer.


@pytest.mark.parametrize("size", [dict(width=848), dict(height=480), dict(width=True, height=480),
                                  dict(width=848, height=None), dict(width=848, height=0), dict(width=848.0, height=480),
                                  dict(width=2**32, height=2**32)])
def test_invalid_depth_dimensions_are_not_legacy_vga(size):
    from test_vla_card import _Graph, make_card

    wire = dict(topic="/d", format="image/depth-zlib",
                camera_info=dict(schema="motus.camera/1", topic="/d", id="depth", **size))
    graph = _Graph({"/d": ["sensor_msgs/msg/CompressedImage"]})
    caps = dict(camera_keys=["depth"], camera_formats={"depth": wire["format"]})
    binding, reason = make_card(provider="vla_cloud")._bind_inputs(graph, ["/d"], caps, [wire])
    assert binding is None and "width/height" in reason and not graph.subscribed


def test_sequence_numbers_increase(http):
    http._responses["/infer"] = lambda req: {"actions": [[0.0] * 14]}
    provider = make_provider()
    provider.infer(_observation())
    provider.infer(_observation())
    assert [http.payload(0)["seq"], http.payload(1)["seq"]] == [1, 2]


def test_inference_delay_is_forwarded(http):
    http._responses["/capabilities"] = CAPABILITIES
    http._responses["/infer"] = lambda req: {"actions": [[0.0] * 14]}
    provider = make_provider()
    provider.capabilities()
    provider.infer(_observation(), inference_delay=3)
    assert http.payload()["inference_delay"] == 3
    assert "prev_chunk" not in http.payload()
    provider.infer(_observation(), inference_delay=2, prev_chunk=((1, 2), (3, 4)))
    assert http.payload()["inference_delay"] == 2
    assert http.payload()["prev_chunk"] == [[1.0, 2.0], [3.0, 4.0]]
    assert all(type(v) is float for step in http.payload()["prev_chunk"] for v in step)
    provider.infer(_observation(), inference_delay=-1, prev_chunk=[])
    assert http.payload()["inference_delay"] == 0 and "prev_chunk" not in http.payload()


@pytest.mark.parametrize("rtc", [{}, {"supports_rtc": False}])
def test_inference_hints_require_rtc_opt_in(http, rtc):
    http._responses["/capabilities"] = dict(schema=SCHEMA, **rtc)
    http._responses["/infer"] = {"actions": [[0.0] * 14]}
    provider = make_provider()
    provider.capabilities()
    provider.infer(_observation(), inference_delay=3, prev_chunk=[[1, 2]])
    assert http.payload()["inference_delay"] == 0 and "prev_chunk" not in http.payload()


def test_a_state_free_observation_omits_state(http):
    http._responses["/infer"] = lambda req: {"actions": [[0.0] * 14]}
    make_provider().infer(_observation(state=None))
    assert "state" not in http.payload()


# ── what comes back ──────────────────────────────────────────────────────────

def test_a_chunk_becomes_a_list_of_steps(http):
    http._responses["/infer"] = lambda req: {"seq": 1, "actions": [[1, 2], [3, 4]]}
    assert make_provider().infer(_observation()) == [[1.0, 2.0], [3.0, 4.0]]


def test_an_out_of_order_reply_is_refused(http):
    """A chunk from an older observation cannot be told apart once applied."""
    http._responses["/infer"] = lambda req: {"seq": 99, "actions": [[0.0] * 14]}

    with pytest.raises(RuntimeError) as excinfo:
        make_provider().infer(_observation())

    assert "out of order" in str(excinfo.value)


def test_an_empty_chunk_is_an_error_not_a_pause(http):
    http._responses["/infer"] = lambda req: {"seq": 1, "actions": []}
    with pytest.raises(RuntimeError):
        make_provider().infer(_observation())


# ── failure ──────────────────────────────────────────────────────────────────

def test_a_timeout_raises_rather_than_retries(monkeypatch):
    """The receiver's watchdog holding the arm beats a staler chunk arriving."""
    fake = FakeHTTP(error=TimeoutError("timed out"))
    monkeypatch.setattr(VLACloudProvider, "_exchange", fake)

    with pytest.raises(RuntimeError):
        make_provider().infer(_observation())

    assert len(fake.requests) == 1          # one attempt, no retry


def test_initial_health_is_false_without_any_io(http):
    assert make_provider().health() is False
    assert not http.requests


@pytest.mark.parametrize(("negotiated", "expected"), [(None, 0.150), (80, 0.080), (1500, 1.500)])
def test_inference_deadline_uses_negotiated_budget_without_the_default_cap(http, monkeypatch, negotiated, expected):
    monkeypatch.setattr(cloud, "time", types.SimpleNamespace(monotonic=lambda: 42.0))
    http._responses["/infer"] = lambda req: {"actions": [[0.0] * 14]}
    provider = make_provider(timeout_ms=150)
    if negotiated is not None:
        provider.configure_infer_timeout(negotiated)
    provider.infer(_observation())
    assert http.requests[0][1].deadline == pytest.approx(42.0 + expected)


def test_the_default_deadline_is_500ms():
    """The point of giving up, not the expected latency.

    A late reply is not a safety problem: the driver drops anything whose
    observation is older than the descriptor's `max_obs_age_ms`, and its
    watchdog has already held the arm. What a long timeout costs is how quickly
    a dead endpoint is noticed — so there is no reason to set it far above that
    age limit, and no reason to squeeze it under the watchdog either.
    """
    provider = VLACloudProvider({}, {"endpoint": "https://vla.internal"})
    assert provider._timeout == pytest.approx(0.5)


def test_the_config_key_is_cloud_model_name_but_the_wire_field_is_model(http):
    """Three names, each for a different reader, and none interchangeable.

    `cloud_model_name` is what an operator sets for a remote provider;
    `model_name` is the locally staged checkpoint and must never be sent
    anywhere — it would be a plausible-looking request for something the server
    has never heard of; `model` is what motus.vla/1 puts on the wire.
    """
    http._responses["/infer"] = lambda req: {"actions": [[0.0] * 14]}

    make_provider(cloud_model_name="pi05-droid").infer(_observation())

    assert http.payload()["model"] == "pi05-droid"


@pytest.mark.parametrize("configured, advertised, expected", [
    (" override ", "m-negotiated", "override"),
    ("", "m-negotiated", "m-negotiated"),
    ("  ", "m-negotiated", "m-negotiated"),
    ("", None, None),
    ("", "", None),
    ("", "   ", None),
    ("", 123, None),
])
def test_infer_uses_only_configured_or_negotiated_cloud_model(http, configured, advertised, expected):
    http._responses["/capabilities"] = {**CAPABILITIES, "model": advertised}
    http._responses["/infer"] = {"actions": [[0.0] * 14]}
    provider = make_provider(cloud_model_name=configured, model_name="local-checkpoint")
    provider.capabilities()
    provider.infer(_observation())

    assert [req.selector for req, _ in http.requests] == ["/capabilities", "/infer"]
    if expected is None:
        assert "model" not in http.payload()
    else:
        assert http.payload()["model"] == expected


def test_a_locally_staged_checkpoint_name_is_never_sent(http):
    """`model_name` belongs to the local providers and must not leak here.

    Sending it would be a plausible-looking request for a checkpoint the server
    has never heard of — the server would answer something, and the card would
    drive an arm with it.
    """
    http._responses["/infer"] = lambda req: {"actions": [[0.0] * 14]}
    provider = VLACloudProvider({}, {"endpoint": "https://vla.internal",
                                     "model_name": "smolvla_base"})

    provider.infer(_observation())

    assert [req.selector for req, _ in http.requests] == ["/infer"]
    assert "model" not in http.payload()


def _until(condition, seconds=1.0):
    stop = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < stop, "condition did not become true"
        time.sleep(0.002)


@pytest.fixture
def loopback():
    servers = []

    def start(respond, tls=None, *, accepted=None):
        class Server(ThreadingHTTPServer):
            def get_request(self):
                sock, address = super().get_request()
                if accepted is not None:
                    accepted.append(sock)
                return sock, address

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def handle_route(self):
                self.body = self.rfile.read(int(self.headers.get("Content-Length", "0")))
                respond(self)

            do_GET = do_POST = handle_route

            def log_message(self, *_):
                pass

        server = Server(("127.0.0.1", 0), Handler)
        if tls is not None:
            server.socket = tls.wrap_socket(server.socket, server_side=True)
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
        thread.start()
        servers.append((server, thread))
        return f"{'https' if tls else 'http'}://127.0.0.1:{server.server_port}"

    yield start
    for server, thread in servers:
        server.shutdown()
        thread.join(1)
        server.server_close()


def _reply(handler, payload, status=200, *, close=False):
    body = json.dumps(payload).encode()
    handler.send_response(status)
    if close:
        handler.send_header("Connection", "close")
    handler.send_header("Content-Length", str(len(body)))
    handler.end_headers()
    handler.wfile.write(body)


def test_rpc_reuses_one_socket_until_provider_close_and_health_is_separate(loopback):
    accepted, calls, eof = [], [], threading.Event()

    def respond(handler):
        calls.append((handler.path, handler.connection))
        if handler.path == "/capabilities":
            _reply(handler, CAPABILITIES)
        elif handler.path == "/healthz":
            _reply(handler, {"status": "ok"})
        else:
            seq = json.loads(handler.body)["seq"]
            _reply(handler, {"seq": seq, "actions": [[seq]]})
            if seq == 2 and not handler.rfile.read(1):
                eof.set()

    provider = make_provider(endpoint=loopback(respond, accepted=accepted), timeout_ms=1000)
    try:
        assert provider.capabilities() == CAPABILITIES
        assert provider.infer(_observation()) == [[1]]
        assert provider.infer(_observation()) == [[2]]
        assert len(accepted) == 1
        assert provider._get("/healthz") == {"status": "ok"}
        rpc, health = accepted
        assert calls == [("/capabilities", rpc), ("/infer", rpc), ("/infer", rpc), ("/healthz", health)]
        assert not eof.is_set()
    finally:
        provider.close()
    assert eof.wait(1), "close left the cached RPC connection open"


@pytest.mark.parametrize("declared", [False, True], ids=["silent-idle-close", "connection-close"])
def test_rpc_reconnects_after_server_close(loopback, declared):
    accepted, closed = [], threading.Event()

    def respond(handler):
        seq = json.loads(handler.body)["seq"]
        _reply(handler, {"seq": seq, "actions": [[seq]]}, close=declared and seq == 1)
        if seq != 1:
            return
        if not declared:
            handler.close_connection = True
            handler.connection.shutdown(socket.SHUT_WR)
            closed.set()
        elif not handler.rfile.read(1):  # client must retire the socket before another request
            closed.set()

    provider = make_provider(endpoint=loopback(respond, accepted=accepted), timeout_ms=1000)
    try:
        assert provider.infer(_observation()) == [[1]]
        assert closed.wait(1)
        assert provider.infer(_observation()) == [[2]]
        assert len(accepted) == 2
    finally:
        provider.close()


@pytest.mark.parametrize("fault,error", [
    ("eof", None), ("twice", "transport failed"), ("truncated", "incomplete response"), ("status", "HTTP 503"),
])
def test_rpc_retries_identical_payload_only_once_and_only_before_response(loopback, fault, error):
    accepted, bodies = [], []

    def respond(handler):
        bodies.append(handler.body)
        if len(bodies) == 1 or (len(bodies) >= 3 and fault != "twice"):
            _reply(handler, {"actions": [[1]]})
        elif fault == "status":
            handler.send_response(503)
            handler.send_header("Content-Length", "0")
            handler.end_headers()
            handler.close_connection = True
        else:
            if fault == "truncated":
                handler.wfile.write(b'HTTP/1.1 200 OK\r\nContent-Length: 50\r\n\r\n{"actions":')
            handler.close_connection = True

    provider = make_provider(endpoint=loopback(respond, accepted=accepted), timeout_ms=1000)
    try:
        assert provider.infer(_observation()) == [[1]]
        if not error:
            assert provider.infer(_observation()) == [[1]]
        else:
            with pytest.raises(RuntimeError, match=error):
                provider.infer(_observation())
        if fault in ("eof", "twice"):
            assert len(accepted) == 2 and len(bodies) == 3
            assert bodies[1] == bodies[2] != bodies[0]
        else:
            assert len(accepted) == 1 and len(bodies) == 2
    finally:
        provider.close()


@pytest.mark.parametrize("disconnect", [ConnectionResetError, ssl.SSLEOFError])
def test_rpc_does_not_replay_after_status_line_if_headers_reset(disconnect):
    # Keep http.client's parser, but place the reset exactly after the status line.
    sock, interrupted = Mock(), Mock()
    interrupted.readline.side_effect = [b"HTTP/1.1 503 Busy\r\n", disconnect()]
    first = BytesIO(b'HTTP/1.1 200 OK\r\nContent-Length: 17\r\n\r\n{"actions":[[1]]}')
    sock.makefile.side_effect = [first, interrupted]
    provider = make_provider(timeout_ms=1000)
    provider._connect = Mock(return_value=sock)
    try:
        assert provider.infer(_observation()) == [[1]]
        with pytest.raises(RuntimeError, match="incomplete response headers"):
            provider.infer(_observation())
        provider._connect.assert_called_once()
    finally:
        provider.close()


@pytest.mark.parametrize("failure", [
    OSError("unreachable"), cloud._RequestError("vla_cloud HTTP 503"),
    {"status": "ok", "ready": False}, {"status": "error", "ready": True},
])
def test_health_probe_refreshes_cache_without_waiting_for_provider_lock(http, monkeypatch, failure):
    import queue

    next_reply = queue.Queue()
    calls = queue.Queue()
    fake_now = [123.0]
    monkeypatch.setattr(cloud, "time", types.SimpleNamespace(monotonic=lambda: fake_now[0]))
    monkeypatch.setattr(cloud, "_PROBE_INTERVAL", 0.03)

    def response(req):
        calls.put(req)
        reply = next_reply.get(timeout=1)
        if isinstance(reply, Exception):
            raise reply
        return reply

    http._responses["/healthz"] = response
    provider = make_provider(timeout_ms=1000)
    assert not provider.health() and calls.empty()
    provider.start_health_probe()
    provider.start_health_probe()
    try:
        first = calls.get(timeout=1)
        assert not provider.health() and calls.empty()
        assert first.headers["Authorization"] == "Bearer k"
        next_reply.put({"status": "ok"})
        _until(provider.health)
        assert provider._healthy_until == 123.0 + cloud._PROBE_TTL
        assert calls.get(timeout=1).selector == "/healthz"
        # A busy network request and the lifecycle lock cannot delay a status read.
        verdict = queue.Queue()
        with provider._lock:
            read = threading.Thread(target=lambda: verdict.put(provider.health()), daemon=True)
            read.start()
            assert verdict.get(timeout=0.05) is True
        next_reply.put(failure)
        _until(lambda: not provider.health())  # a fresh failure clears even an unexpired success
        assert calls.get(timeout=1).selector == "/healthz"
        assert not provider.health() and provider._healthy_until == 0.0
        next_reply.put({"ready": True})
        _until(provider.health)
        assert calls.get(timeout=1).selector == "/healthz"
        fake_now[0] += 0.5
        next_reply.put(TimeoutError("timed out"))
        # The next request proves the probe thread has processed the timeout.
        assert calls.get(timeout=1).selector == "/healthz"
        assert provider.health() is True
        assert provider._healthy_until == 123.0 + cloud._PROBE_TTL
        fake_now[0] += cloud._PROBE_TTL
        assert not provider.health()
        assert http.requests[0][1].deadline == pytest.approx(123.0 + min(provider._timeout, cloud._PROBE_TIMEOUT_CAP))
    finally:
        provider.close()
        next_reply.put({})
        provider._probe.join(1)


@pytest.mark.parametrize("timeout_ms, budget", [(500, 0.5), (5000, 2.0)])
def test_health_probe_caps_only_long_timeouts(http, monkeypatch, timeout_ms, budget):
    monkeypatch.setattr(cloud, "time", types.SimpleNamespace(monotonic=lambda: 123.0))
    make_provider(timeout_ms=timeout_ms)._get("/healthz")
    assert http.requests[0][1].deadline == pytest.approx(123.0 + budget)


def test_only_valid_inference_renews_health(http, monkeypatch):
    now = 123.0
    monkeypatch.setattr(cloud, "time", types.SimpleNamespace(monotonic=lambda: now))
    provider = make_provider()
    http._responses["/infer"] = {"actions": [[0.25]]}
    provider.infer(_observation())
    assert provider._healthy_until == now + 6.0
    now += cloud._PROBE_TTL - 0.5
    provider.infer(_observation())
    expiry = now + cloud._PROBE_TTL
    now += 1.0  # Past the first successful inference's expiry.
    assert provider.health() is True
    http._responses["/infer"] = {"actions": [[float("nan")]]}
    with pytest.raises(RuntimeError, match="invalid actions"):
        provider.infer(_observation())
    assert provider._healthy_until == expiry


@pytest.mark.parametrize(("drip", "budget_ms"), [("headers", 90), ("body", 90), ("body", 650)])
def test_slow_drip_times_out_at_total_budget_and_releases_connection(loopback, drip, budget_ms):
    started, disconnected = threading.Event(), threading.Event()
    requests = []
    part = b"X-Progress: 1\r\n" if drip == "headers" else b" " * 64

    def respond(handler):
        requests.append((handler.path, handler.headers.get("Authorization")))
        if drip == "headers":
            handler.wfile.write(b"HTTP/1.1 200 OK\r\n")
        else:
            handler.send_response(200)
            handler.send_header("Content-Length", str(100 * len(part)))
            handler.end_headers()
        started.set()
        try:
            for _ in range(100):
                handler.wfile.write(part)
                time.sleep(0.015)  # each write is quicker than the total deadline
        except OSError:
            handler.close_connection = True
            disconnected.set()

    provider = make_provider(endpoint=loopback(respond) + "/prefix", timeout_ms=500)
    provider.configure_infer_timeout(budget_ms)
    try:
        start = time.monotonic()
        with pytest.raises(RuntimeError, match="deadline exceeded"):
            provider.infer(_observation())
        elapsed = time.monotonic() - start
        assert started.is_set() and budget_ms - 20 <= elapsed * 1_000 < budget_ms + 260
        assert disconnected.wait(0.50)
        _until(lambda: not provider._active)
        assert requests == [("/prefix/infer", "Bearer k")]
        print(f"{drip} total={budget_ms}ms measured={elapsed * 1_000:.2f}ms")
    finally:
        provider.close()


def test_sync_budget_can_accept_a_response_slower_than_continuous_default(loopback):
    calls = []

    def respond(handler):
        calls.append(handler.path)
        try:
            if handler.path == "/infer":
                time.sleep(0.60)
                _reply(handler, {"actions": [[0.25]]})
            elif handler.path == "/capabilities":
                _reply(handler, CAPABILITIES)
            else:
                _reply(handler, {"status": "ok", "ready": True})
        except OSError:
            pass

    endpoint = loopback(respond)
    continuous = VLACloudProvider({}, {"endpoint": endpoint})
    synchronous = VLACloudProvider({}, {"endpoint": endpoint})
    try:
        with pytest.raises(RuntimeError, match="deadline exceeded"):
            continuous.infer(_observation())
        assert synchronous.capabilities() == CAPABILITIES
        synchronous.configure_infer_timeout(900)
        start = time.monotonic()
        assert synchronous.infer(_observation()) == [[0.25]]
        elapsed = time.monotonic() - start
        assert 0.58 <= elapsed < 0.90
        assert calls == ["/infer", "/capabilities", "/infer"]
        print(f"negotiated=900ms response={elapsed * 1_000:.2f}ms; same server timed out with default 500ms")
    finally:
        continuous.close()
        synchronous.close()


def test_close_wakes_waiters_before_pending_http_and_discards_late_results(loopback):
    got_health, got_infer, release = (threading.Event() for _ in range(3))

    def respond(handler):
        if handler.path == "/healthz":
            got_health.set()
        else:
            got_infer.set()
        if release.wait(2):
            handler.close_connection = True
            try:
                _reply(handler, {"status": "ok", "ready": True, "actions": [[0.0]]})
            except OSError:
                pass

    provider = make_provider(endpoint=loopback(respond), timeout_ms=1000)
    seen = []

    def infer():
        try:
            seen.append(provider.infer(_observation()))
        except RuntimeError as error:
            seen.append(str(error))

    thread = threading.Thread(target=infer, daemon=True)
    provider.start_health_probe()
    thread.start()
    try:
        assert got_health.wait(0.4) and got_infer.wait(0.4) and not provider.health()
        start = time.monotonic()
        provider.close()
        elapsed = time.monotonic() - start
        assert elapsed < 0.05
        thread.join(0.2)
        assert seen == ["vla_cloud provider closed"]
        provider._probe.join(0.2)
        assert not provider._probe.is_alive()
        print(f"close with both transports pending: {elapsed * 1_000:.3f}ms")
    finally:
        release.set()
        provider.close()
        thread.join(1)
    _until(lambda: not provider._active)
    assert not provider.health()
    with pytest.raises(RuntimeError, match="closed"):
        provider.infer(_observation())


def test_uncancellable_dns_is_bounded_and_expired_lookup_never_sends(loopback, monkeypatch):
    sent, entered = [], []
    release = threading.Event()

    def respond(handler):
        sent.append(handler.path)
        _reply(handler, {"status": "ok", "actions": [[0.0]]})

    endpoint = loopback(respond)
    getaddrinfo = socket.getaddrinfo

    def resolve(host, port, **kwargs):
        if host == "blocked.invalid":
            entered.append(host)
            assert release.wait(2)
            host = "127.0.0.1"
        assert host == "127.0.0.1"
        return getaddrinfo(host, port, **kwargs)

    monkeypatch.setattr(socket, "getaddrinfo", resolve)
    monkeypatch.setitem(cloud._SLOTS, "rpc", threading.BoundedSemaphore(1))
    provider = make_provider(endpoint=endpoint.replace("127.0.0.1", "blocked.invalid"), timeout_ms=75)
    another = make_provider(endpoint=endpoint, timeout_ms=1000)
    try:
        start = time.monotonic()
        with pytest.raises(RuntimeError, match="deadline exceeded"):
            provider.infer(_observation())
        elapsed = time.monotonic() - start
        assert 0.060 <= elapsed < 0.30
        for _ in range(8):
            with pytest.raises(RuntimeError, match="transport busy"):
                provider.infer(_observation())
        provider.close()
        with pytest.raises(RuntimeError, match="transport busy"):
            another.infer(_observation())
        another.start_health_probe()
        _until(another.health)  # global RPC saturation cannot starve an actual healthz probe
        assert entered == ["blocked.invalid"] and sent == ["/healthz"]
        release.set()
        _until(lambda: not provider._active)
        assert sent == ["/healthz"]  # no late socket opened by the expired lookup
        assert another.infer(_observation()) == [[0.0]]
        print(f"blocked DNS budget=75ms measured={elapsed * 1_000:.2f}ms, actual DNS calls=1")
    finally:
        release.set()
        provider.close()
        another.close()
        _until(lambda: not provider._active and not another._active)


@pytest.mark.parametrize(("kind", "error"), [
    ("redirect", "HTTP 302"), ("large", "response too large"), ("chunked", "response too large"),
    ("truncated", "incomplete response"),
])
def test_response_limits_and_no_redirect_with_bearer(loopback, kind, error):
    seen = []

    def respond(handler):
        seen.append((handler.path, handler.headers.get("Authorization")))
        if kind == "redirect":
            handler.send_response(302)
            handler.send_header("Location", target + "/elsewhere")
            handler.send_header("Content-Length", "0")
        elif kind == "chunked":
            handler.send_response(200)
            handler.send_header("Transfer-Encoding", "chunked")
        else:
            handler.send_response(200)
            handler.send_header("Content-Length", str(cloud._MAX_REPLY + 1 if kind == "large" else 500))
        handler.end_headers()
        if kind == "truncated":
            handler.wfile.write(b'{"actions":[[12]]}')
            handler.close_connection = True
        elif kind == "chunked":
            body = b" " * (cloud._MAX_REPLY + 1)
            handler.wfile.write(f"{len(body):x}\r\n".encode() + body + b"\r\n0\r\n\r\n")

    target = loopback(respond)
    provider = make_provider(endpoint=target, api_key="fixture-not-a-secret", timeout_ms=1000)
    try:
        with pytest.raises(RuntimeError, match=error) as failure:
            provider.infer(_observation())
        assert seen == [("/infer", "Bearer fixture-not-a-secret")]
        assert "fixture-not-a-secret" not in str(failure.value)
        assert target not in str(failure.value)
    finally:
        provider.close()


@pytest.mark.parametrize("step", [[float("nan")], [float("inf")], [True], ["0"], [], "1"])
def test_invalid_action_numbers_are_not_returned(http, step):
    http._responses["/infer"] = {"actions": [step]}
    with pytest.raises(RuntimeError, match="invalid actions"):
        make_provider().infer(_observation())


def test_https_handshake_failure_never_retries_or_sends_plaintext(monkeypatch):
    addresses = [(socket.AF_INET, socket.SOCK_STREAM, 0, "", (ip, 8443))
                 for ip in ("192.0.2.1", "192.0.2.2")]
    raw, tls, request = Mock(), Mock(), Mock()
    tls.do_handshake.side_effect = ssl.SSLError("certificate rejected")

    def wrap(context, sock, *, server_hostname, do_handshake_on_connect):
        assert sock is raw and server_hostname == "vla.internal"
        assert context.verify_mode == ssl.CERT_REQUIRED and context.check_hostname
        assert not do_handshake_on_connect
        return tls

    monkeypatch.setattr(socket, "getaddrinfo", Mock(return_value=addresses))
    monkeypatch.setattr(socket, "socket", Mock(return_value=raw))
    monkeypatch.setattr(ssl.SSLContext, "wrap_socket", wrap)
    monkeypatch.setattr(cloud.http.client.HTTPConnection, "request", request)
    with pytest.raises(ssl.SSLError, match="certificate rejected"):
        make_provider()._exchange(Mock(), cloud._Flight(time.monotonic() + 5))
    raw.connect.assert_called_once_with(addresses[0][-1])
    tls.do_handshake.assert_called_once_with()
    tls.close.assert_called_once_with()
    request.assert_not_called()


def test_https_verifies_endpoint_identity_before_sending_bearer(loopback, tmp_path, monkeypatch):
    openssl = shutil.which("openssl")
    if openssl is None:
        pytest.skip("OpenSSL CLI needed to generate a temporary loopback certificate")
    config, cert, key = (tmp_path / name for name in ("req.cnf", "cert.pem", "key.pem"))
    config.write_text("[req]\ndistinguished_name=dn\nx509_extensions=ext\nprompt=no\n"
                      "[dn]\nCN=loopback fixture\n[ext]\nsubjectAltName=IP:127.0.0.1\n"
                      "basicConstraints=critical,CA:TRUE\n")
    subprocess.run([openssl, "req", "-new", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "1",
                    "-config", str(config), "-out", str(cert), "-keyout", str(key)],
                   capture_output=True, check=True, timeout=10)
    tls = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    tls.load_cert_chain(cert, key)
    seen = []

    def respond(handler):
        seen.append((handler.path, handler.headers.get("Authorization")))
        _reply(handler, {"actions": [[0.5]]})

    endpoint = loopback(respond, tls=tls)
    untrusted = make_provider(endpoint=endpoint, timeout_ms=1200)
    try:
        with pytest.raises(RuntimeError, match="transport failed"):
            untrusted.infer(_observation())
        assert not seen
    finally:
        untrusted.close()

    monkeypatch.setenv("SSL_CERT_FILE", str(cert))
    local_dns = socket.getaddrinfo

    def resolve(host, port, **kwargs):
        assert host in ("localhost", "127.0.0.1")
        return local_dns("127.0.0.1", port, **kwargs)

    monkeypatch.setattr(socket, "getaddrinfo", resolve)
    mismatched = make_provider(endpoint=endpoint.replace("127.0.0.1", "localhost"), timeout_ms=1200)
    trusted = make_provider(endpoint=endpoint, timeout_ms=1200)
    try:
        with pytest.raises(RuntimeError, match="transport failed"):
            mismatched.infer(_observation())
        assert not seen
        assert trusted.infer(_observation()) == [[0.5]]
        assert seen == [("/infer", "Bearer k")]
    finally:
        mismatched.close()
        trusted.close()
