"""Any model that runs somewhere else — one provider, `{endpoint, key, model}`.

The mirror image of how the local providers are organised, and deliberately so.
Locally there is one file per model because each one brings its own weights,
its own load and its own quirks. Remotely none of that is the robot's problem:
what arrives is an action chunk, and the only thing that varies between a π0.5
server, a LeRobot policy server and a vendor's endpoint is the address.

So there is one provider here and not four, and configuring it looks exactly
like configuring an LLM in this project already does — `agent-core`'s
`config.main['client']['llm']` is a list of `{url, key, model}` and there is not
one line of serving code beside it.

**The consequence, stated plainly:** this speaks `motus.vla/1`, our own
protocol, not openpi's msgpack-over-WebSocket or LeRobot's gRPC. Pointing it at
a raw upstream server will not work — the translation belongs on the server
side, in `phanthymotus-cloud`, which is where the throughput and autoscaling
problems already live. That is the same split OpenAI's ecosystem uses: the spec
is a document, vLLM and SGLang each implement it, and no client carries an
adapter per server.

Spec: phanthymotus/docs/vla-integration.md §"云端边界".
"""

from __future__ import annotations

import base64
import http.client
import json
import math
import socket
import ssl
import threading
import time
from urllib.parse import urlsplit
import urllib.request
from uuid import uuid4
import zlib

SCHEMA = "motus.vla/1"
_PROBE_INTERVAL = 1.0
_PROBE_TTL = 6.0
_PROBE_TIMEOUT_CAP = 2.0
_DEADLINE_EXCEEDED = "vla_cloud request deadline exceeded"
_MAX_REPLY = 1 << 20
_LEGACY_DEPTH_BYTES = 640 * 480 * 2  # Uncalibrated image/depth-zlib: uint16 millimetres.
# DNS can outlive a stopped card. Keep it bounded across restarts and reserve
# an independent lane so a stalled inference cannot consume the probe slot.
_SLOTS = {lane: threading.BoundedSemaphore(8) for lane in ("rpc", "health")}
_DISCONNECTS = (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, EOFError,
                ssl.SSLEOFError, ssl.SSLZeroReturnError)


class _RequestError(RuntimeError):
    """Fixed transport diagnostics, without URLs, credentials or payloads."""


class _RPCResponse(http.client.HTTPResponse):
    def begin(self):
        try:
            super().begin()
        except _DISCONNECTS:
            # getresponse() can reset mid-header, after a status already ruled out replay.
            if isinstance(self.status, int):
                raise _RequestError("vla_cloud incomplete response headers") from None
            raise


class _Flight:
    def __init__(self, deadline):
        self.deadline = deadline
        self.done = threading.Event()
        self.lock = threading.Lock()
        self.sock = None
        self.cancelled = False
        self.result = self.error = None

    def remaining(self):
        if self.cancelled:
            raise _RequestError("vla_cloud request cancelled")
        left = self.deadline - time.monotonic()
        if left <= 0:
            raise TimeoutError
        return left

    def attach(self, sock):
        with self.lock:
            self.remaining()
            self.sock = sock

    def cancel(self):
        with self.lock:
            self.cancelled = True
            sock = self.sock
        if sock is not None:
            try:
                # close() alone does not wake HTTPResponse's buffered reader.
                socket.socket.shutdown(sock, socket.SHUT_RDWR)
            except OSError:
                pass
        self.done.set()


class VLACloudProvider:
    """A `motus.vla/1` endpoint.

    Config keys:
        endpoint   base URL, e.g. https://vla.internal:8443
        api_key    bearer token; issued and checked by the server
        cloud_model_name  overrides the model advertised by the endpoint.
        timeout_ms absolute HTTP exchange budget, default 500 ms.
        upload_max_width  RGB width cap in pixels; 0 keeps the original size.
        upload_jpeg_quality  RGB JPEG quality; 0 preserves JPEG or uses 75 on resize.

    Direct HTTP(S) only; HTTPS verifies the endpoint hostname. No environment
    proxy or redirect forwards the bearer. The card calls start_health_probe()
    once; reading health() only returns a cached verdict.
    """

    def __init__(self, descriptor: dict, config: dict | None = None):
        config = dict(config or {})
        self._descriptor = descriptor or {}
        self._endpoint = str(config.get("endpoint") or "").rstrip("/")
        if not self._endpoint:
            raise ValueError(
                "vla_cloud needs an `endpoint`. The robot does not host the "
                "model; point this at a motus.vla/1 server (phanthymotus-cloud)."
            )
        try:
            parsed = urlsplit(self._endpoint)
            if (parsed.scheme not in ("http", "https") or not parsed.hostname
                    or parsed.username is not None or "?" in self._endpoint or "#" in self._endpoint
                    or not self._endpoint.isprintable() or parsed.port == 0):
                raise ValueError
            self._host = parsed.hostname
            self._tls = parsed.scheme == "https"
            self._port = parsed.port or (443 if self._tls else 80)
        except ValueError:
            raise ValueError("vla_cloud requires a direct HTTP(S) endpoint without credentials or query") from None
        self._key = str(config.get("api_key") or "")
        # `cloud_model_name`, not `model_name`: that one holds a locally
        # staged checkpoint, and sending its name to a server would be a
        # plausible-looking request for something the server has never heard of.
        self._model = str(config.get("cloud_model_name") or "").strip()
        self._timeout = float(config.get("timeout_ms", 500)) / 1000.0
        if not math.isfinite(self._timeout) or not 0 < self._timeout < threading.TIMEOUT_MAX:
            raise ValueError("vla_cloud timeout_ms must be positive and finite")
        self._upload_max_width = config.get("upload_max_width", 0)
        self._upload_jpeg_quality = config.get("upload_jpeg_quality", 0)
        if type(self._upload_max_width) is not int or not 0 <= self._upload_max_width <= 4096:
            raise ValueError("upload_max_width must be an integer in [0, 4096]")
        if type(self._upload_jpeg_quality) is not int or not 0 <= self._upload_jpeg_quality <= 95:
            raise ValueError("upload_jpeg_quality must be an integer in [0, 95]")
        self._infer_timeout = self._timeout
        self._session = uuid4().hex
        self._seq = 0
        self._capabilities = None
        self._lock = threading.Lock()
        self._closed = threading.Event()
        self._active = {}
        self._idle_rpc = None
        self._probe = None
        self._healthy_until = 0.0

    # ── provider protocol ────────────────────────────────────────────────────

    def capabilities(self) -> dict:
        """Handshake once, and let the card refuse before anything moves.

        Cached: negotiation happens at start and the answer cannot change
        under a running session — the server pins a session to a checkpoint
        version precisely so it does not.
        """
        cached = self._capabilities
        if cached is None:
            cached = self._get("/capabilities")
            schema = cached.get("schema")
            if schema != SCHEMA:
                raise RuntimeError(
                    f"endpoint speaks {schema!r}, this card speaks {SCHEMA!r}. "
                    f"A mismatched action width read as a version difference is "
                    "how a robot moves to the wrong place."
                )
            with self._lock:
                if self._closed.is_set():
                    raise _RequestError("vla_cloud provider closed")
                self._capabilities = cached
        return dict(cached)

    def configure_infer_timeout(self, max_infer_wait_ms: int) -> None:
        if type(max_infer_wait_ms) is not int or not 0 < max_infer_wait_ms < threading.TIMEOUT_MAX * 1000:
            raise ValueError("max_infer_wait_ms must be a positive supported integer")
        self._infer_timeout = max_infer_wait_ms / 1000

    def infer(self, observation=None, inference_delay: int = 0, prev_chunk=None) -> list:
        if observation is None:
            raise ValueError("vla_cloud needs an observation")
        with self._lock:
            if self._closed.is_set():
                raise _RequestError("vla_cloud provider closed")
            self._seq += 1
            seq = self._seq
            capabilities = self._capabilities or {}
            rtc = capabilities.get("supports_rtc") is True
            formats = capabilities.get("camera_formats")
            model = self._model or capabilities.get("model")
        depth_bytes = getattr(observation, "depth_bytes", None) or {}
        payload = {
            "schema": SCHEMA,
            "session_id": self._session,
            "seq": seq,
            # The observation's own timestamp, not now(): the server uses it for
            # RTC, and passing the send time instead silently disables that.
            "t_capture_ms": int(getattr(observation, "t_capture_ms", 0) or 0),
            "prompt": getattr(observation, "prompt", "") or "",
            "images": {
                name: base64.b64encode(
                    _checked_depth(image, depth_bytes.get(name, _LEGACY_DEPTH_BYTES))
                    if isinstance(formats, dict) and formats.get(name) == "image/depth-zlib"
                    else _jpeg(image, self._upload_max_width, self._upload_jpeg_quality)).decode()
                for name, image in (getattr(observation, "images", None) or {}).items()
            },
            "inference_delay": max(0, int(inference_delay)) if rtc else 0,
        }
        if rtc and prev_chunk:
            payload["prev_chunk"] = [[float(v) for v in step] for step in prev_chunk]
        state = getattr(observation, "state", None)
        if state is not None:
            payload["state"] = [float(v) for v in state]
        # 末端位姿基准。只有输出增量的模型要它（`needs_eef_state`），而那类模型
        # 的 `needs_state` 往往是 False —— OpenVLA 训练时就不吃本体感受，却恰恰是
        # 唯一需要这个字段的。所以两者各发各的，不能合并成一个。
        #
        # 没有就**整个字段省略**，不发空列表：服务端把 None 和 [] 分开看，后者是
        # 「机器人报了，但它是空的」，那是个错误而不是缺省。
        eef_state = getattr(observation, "eef_state", None)
        if eef_state:
            payload["eef_state"] = [float(v) for v in eef_state]
        if isinstance(model, str) and model.strip():
            payload["model"] = model

        reply = self._post("/infer", payload)
        # Out-of-order replies are dropped rather than applied: a chunk computed
        # from an older observation is worse than no chunk, because the receiver
        # cannot tell it is stale once it is in flight.
        reply_seq = reply.get("seq")
        if reply_seq is not None and (type(reply_seq) is not int or reply_seq != seq):
            raise RuntimeError("vla_cloud reply out of order")
        actions = reply.get("actions")
        if not isinstance(actions, list) or not actions:
            raise RuntimeError("endpoint returned no actions")
        try:
            if any(not isinstance(step, list) or not step or
                   any(type(v) not in (int, float) or not math.isfinite(v) for v in step) for step in actions):
                raise ValueError
            chunk = [[float(v) for v in step] for step in actions]
        except (ValueError, OverflowError):
            raise RuntimeError("endpoint returned invalid actions") from None
        with self._lock:
            if self._closed.is_set():
                raise _RequestError("vla_cloud provider closed")
            self._healthy_until = max(self._healthy_until, time.monotonic() + _PROBE_TTL)
        return chunk

    def health(self) -> bool:
        return self._healthy_until > time.monotonic() and not self._closed.is_set()

    def start_health_probe(self) -> None:
        with self._lock:
            if self._closed.is_set() or self._probe is not None:
                return
            probe = self._probe = threading.Thread(target=self._probe_health, name="vla-health", daemon=True)
        probe.start()

    def _probe_health(self):
        while not self._closed.is_set():
            try:
                status = self._get("/healthz")
                healthy = status.get("status", "ok") == "ok" and status.get("ready", True) is True
            except _RequestError as err:
                # A missed probe neither revokes nor renews a recent probe or inference success.
                healthy = None if str(err) == _DEADLINE_EXCEEDED else False
            with self._lock:
                if self._closed.is_set():
                    return
                if healthy:
                    self._healthy_until = max(self._healthy_until, time.monotonic() + _PROBE_TTL)
                elif healthy is False:
                    self._healthy_until = 0.0
            self._closed.wait(_PROBE_INTERVAL)

    def close(self) -> None:
        with self._lock:
            self._closed.set()
            self._healthy_until = 0.0
            self._capabilities = None
            idle, self._idle_rpc = self._idle_rpc, None
            active = tuple(self._active.values())
        for flight in active:
            flight.cancel()
        if idle is not None:
            idle.close()

    # ── transport ────────────────────────────────────────────────────────────

    def _headers(self) -> dict:
        headers = {"Content-Type": "application/json", "Connection": "keep-alive"}
        if self._key:
            headers["Authorization"] = f"Bearer {self._key}"
        return headers

    def _get(self, path: str) -> dict:
        request = urllib.request.Request(self._endpoint + path,
                                         headers=self._headers(), method="GET")
        return self._send(request)

    def _post(self, path: str, payload: dict) -> dict:
        deadline = time.monotonic() + self._infer_timeout
        body = json.dumps(payload, allow_nan=False).encode()
        request = urllib.request.Request(self._endpoint + path, data=body,
                                          headers=self._headers(), method="POST")
        request.vla_deadline = deadline
        return self._send(request)

    def _send(self, request) -> dict:
        lane = "health" if request.selector.endswith("/healthz") else "rpc"
        if lane == "health":
            request.add_header("Connection", "close")
        budget = min(self._timeout, _PROBE_TIMEOUT_CAP) if lane == "health" else self._timeout
        flight = _Flight(getattr(request, "vla_deadline", time.monotonic() + budget))
        slots = _SLOTS[lane]
        with self._lock:
            if self._closed.is_set():
                raise _RequestError("vla_cloud provider closed")
            if lane in self._active or not slots.acquire(blocking=False):
                raise _RequestError("vla_cloud transport busy")
            self._active[lane] = flight
        try:
            threading.Thread(target=self._transport, args=(request, lane, flight),
                             name=f"vla-http-{lane}", daemon=True).start()
        except Exception:
            with self._lock:
                del self._active[lane]
                slots.release()
            raise _RequestError("vla_cloud could not start transport") from None

        # Include DNS, TCP/TLS, upload, headers, body and JSON in one deadline.
        # Keep the slot occupied until its worker exits, even if the caller timed out.
        flight.done.wait(max(0, flight.deadline - time.monotonic()))
        if time.monotonic() >= flight.deadline:
            flight.cancel()
            raise _RequestError(_DEADLINE_EXCEEDED)
        if self._closed.is_set():
            raise _RequestError("vla_cloud provider closed")
        if flight.error is not None:
            raise _RequestError(flight.error)
        return flight.result

    def _transport(self, request, lane, flight):
        try:
            flight.remaining()
            result = self._exchange(request, flight)
            flight.remaining()
            flight.result = result
        except TimeoutError:
            flight.error = _DEADLINE_EXCEEDED
        except _RequestError as error:
            flight.error = str(error)
        except Exception:
            flight.error = "vla_cloud transport failed"
        finally:
            with self._lock:
                del self._active[lane]
                _SLOTS[lane].release()
            flight.done.set()

    def _connect(self, flight):
        flight.remaining()
        addresses = socket.getaddrinfo(self._host, self._port, type=socket.SOCK_STREAM)
        for family, kind, proto, _, address in addresses:
            flight.remaining()  # A DNS result received after expiry cannot send an HTTP request.
            sock = socket.socket(family, kind, proto)
            connected = False
            try:
                flight.attach(sock)
                sock.settimeout(flight.remaining())
                sock.connect(address)
                if self._tls:
                    sock = ssl.create_default_context().wrap_socket(
                        sock, server_hostname=self._host, do_handshake_on_connect=False)
                    flight.attach(sock)
                    sock.settimeout(flight.remaining())
                    sock.do_handshake()
                connected = True
                return sock
            except ssl.SSLError:
                raise  # Never strip TLS to recover from an identity check failure.
            except OSError:
                flight.remaining()
            finally:
                if not connected:
                    sock.close()
        raise OSError("no configured endpoint address connected")

    def _exchange(self, request, flight):
        keep_alive = request.get_header("Connection") == "keep-alive"
        connection = None
        if keep_alive:
            with self._lock:
                connection, self._idle_rpc = self._idle_rpc, None
        try:
            while True:
                reused = connection is not None
                if reused:
                    flight.attach(connection.sock)
                    connection.response_class = _RPCResponse
                else:
                    connection = http.client.HTTPConnection(self._host, self._port)
                    connection.auto_open = 0
                    connection.sock = self._connect(flight)
                connection.sock.settimeout(flight.remaining())
                try:
                    connection.request(request.get_method(), request.selector, request.data,
                                       dict(request.header_items()))
                    connection.sock.settimeout(flight.remaining())
                    response = connection.getresponse()
                    break
                except _DISCONNECTS:
                    # RemoteDisconnected is a ConnectionResetError. Replay only a stale
                    # idle socket, once, before a response and within this same flight.
                    if not reused or self._closed.is_set():
                        raise
                    connection.close()
                    connection = None
            with response:
                if not 200 <= response.status < 300:
                    raise _RequestError(f"vla_cloud HTTP {response.status}")
                size = response.length
                if size is not None and size > _MAX_REPLY:
                    raise _RequestError("vla_cloud response too large")
                body = response.read(_MAX_REPLY + 1)
                if len(body) > _MAX_REPLY:
                    raise _RequestError("vla_cloud response too large")
                if size is not None and len(body) != size:
                    raise _RequestError("vla_cloud incomplete response")
            flight.remaining()
            result = json.loads(body)
            if not isinstance(result, dict):
                raise _RequestError("vla_cloud expected a JSON object")
            if (keep_alive and response.version == 11 and not response.will_close
                    and "close" not in response.getheader("Connection", "").lower()):
                with self._lock:
                    if not self._closed.is_set():
                        flight.attach(None)  # A late cancellation must not shut down the next RPC.
                        self._idle_rpc, connection = connection, None
            return result
        finally:
            if connection is not None:
                connection.close()


def _checked_depth(image, expected_bytes: int = _LEGACY_DEPTH_BYTES) -> bytes:
    if isinstance(image, (bytes, bytearray)) and type(expected_bytes) is int and expected_bytes > 0:
        stream = zlib.decompressobj()
        try:
            decoded = stream.decompress(image, expected_bytes + 1)
        except (zlib.error, OverflowError):
            pass
        else:
            if len(decoded) == expected_bytes and stream.eof and not stream.unused_data:
                return bytes(image)
    raise ValueError("expected a complete image/depth-zlib frame")


def _jpeg(image, max_width=0, quality=0) -> bytes:
    """Keep JPEG bytes unless the RGB upload actually needs a new encoding."""
    compressed = isinstance(image, (bytes, bytearray))
    if not max_width and not quality:
        if not compressed:
            import cv2  # Keep the legacy array encoder and its defaults.
            ok, buffer = cv2.imencode(".jpg", image)
            if not ok:
                raise RuntimeError("could not encode frame")
            return buffer.tobytes()
        if not image.startswith(b"\x89PNG\r\n\x1a\n"):
            return bytes(image)

    from io import BytesIO
    from PIL import Image

    if compressed:
        frame = Image.open(BytesIO(image))
    else:  # OpenCV arrays are BGR, not RGB.
        if image.ndim == 3:
            image = image[..., 0] if image.shape[2] == 1 else image[..., 2::-1]
        frame = Image.fromarray(image)
    with frame:
        resize = 0 < max_width < frame.width
        if not resize and not quality and frame.format == "JPEG":
            return bytes(image)
        rgb = frame if frame.mode == "RGB" else frame.convert("RGB")
        if resize:
            height = max(1, round(frame.height * max_width / frame.width))
            rgb = rgb.resize((max_width, height), Image.Resampling.BILINEAR)
        encoded = BytesIO()
        rgb.save(encoded, format="JPEG", quality=quality or 75)
        return encoded.getvalue()


def PROVIDER(descriptor: dict, config: dict | None = None,
             on_status=None) -> VLACloudProvider:
    # `on_status` is part of the factory signature so the card can pass it to
    # any provider without asking which one it got. Ignored here: the weights
    # live on the server and nothing is downloaded to report on.
    del on_status
    return VLACloudProvider(descriptor, config)


for _name in ("capabilities", "infer", "health", "close"):
    setattr(PROVIDER, _name, getattr(VLACloudProvider, _name))

# Free text. The model names here live on the server and are not ours to
# enumerate — offering the locally staged checkpoints as a dropdown would be
# worse than useless, because the form renders an enum as a <select> and the
# operator could then not type the name the server actually knows.
PROVIDER.MODEL_NAMES = "remote"
