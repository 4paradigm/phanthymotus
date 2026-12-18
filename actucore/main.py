#!/usr/bin/env python3
"""
actucore/main.py — ActuCore bundle 统一入口。

ActuCore 是 Perception 在执行侧的对称层：Perception 把原始数据流变成语义，
ActuCore 把意图/目标变成运动指令。执行模型（VLA、导航、抓取策略、locomotion、
whole-body control）以卡片（插件）的形式挂在这里，聚合成一个 MCP HTTP server
对外暴露，由 Agent Core 通过 MCP JSON-RPC 调用。

工具由下面的卡片注册区提供；注册不会自动开始执行任务。
新增卡片的完整步骤见 README.md。

MCP 工具命名规则：{plugin_prefix}_{tool_name}
  例：vla_info, vla_start, nav_goto

MCP server 端口: config.mcp_port（默认 15730）
"""

from __future__ import annotations

# First, before anything can write to stdout: make every log line one atomic,
# control-character-free write, so concurrent writers cannot tear a Docker log
# record. Without this, actucore produced a log the daemon could not read back at
# all — `docker logs` failed outright with "log message is too large
# (1952739189 > 1000000)", i.e. the framing had come apart and a length prefix
# was being read out of garbage. Same module perception installs; the Dockerfile
# copies it out of perception/utils/ rather than keeping a fourth duplicate.
import logsafe
logsafe.install()

import json
import logging
import os
import re
import signal
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from socketserver import ThreadingMixIn


class ThreadingHTTPServer(ThreadingMixIn, HTTPServer):
    daemon_threads = True
from pathlib import Path

import yaml

import rclpy
import rclpy.executors

logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(name)s] %(levelname)s %(message)s',
                    datefmt='%H:%M:%S')
log = logging.getLogger(__name__)
# suppress noisy third-party loggers
for _quiet in ('urllib3', 'httpcore', 'httpx'):
    logging.getLogger(_quiet).setLevel(logging.WARNING)

# Cap on how much of an MCP argument/result dict reaches the log. Card configs
# carry whole maps and voxel grids, so an unbounded repr here is how a single log
# line grows past the point where Docker can frame it — the result side was
# already capped, the argument side was not.
_LOG_ARG_CHARS = 500

# How often the register thread says it is still alive when nothing has changed.
# The heartbeat itself stays at 30s; this only governs how often that fact
# reaches the log, so "quiet" cannot mean both "healthy" and "thread died".
REGISTER_ALIVE_INTERVAL_S = 1800.0


def _brief(obj) -> str:
    """One-line, length-capped repr for logging an MCP payload."""
    text = repr(obj)
    if len(text) <= _LOG_ARG_CHARS:
        return text
    return f"{text[:_LOG_ARG_CHARS]}…[+{len(text) - _LOG_ARG_CHARS} chars]"


# ── ACP: SSE event bus (thread-safe) ─────────────────────────────────────────

import queue as _queue

_sse_clients: list[_queue.Queue] = []   # 每个 SSE 连接一个 queue
_sse_lock = threading.Lock()


def sse_push(event: dict):
    """线程安全地广播 SSE 事件到所有连接的客户端。

    长时执行动作（导航到点、抓取一次）用它把 ACP 完成事件推给订阅方。
    """
    data = json.dumps(event, ensure_ascii=False)
    with _sse_lock:
        dead = []
        for q in _sse_clients:
            try:
                q.put_nowait(data)
            except _queue.Full:
                dead.append(q)
        for q in dead:
            _sse_clients.remove(q)


# ── Config ────────────────────────────────────────────────────────────────────

def _load_config() -> dict:
    config_path = os.environ.get("CONFIG_PATH", str(Path(__file__).parent / "config.yaml"))
    with open(config_path) as f:
        return yaml.safe_load(f) or {}


# ── Bundle ────────────────────────────────────────────────────────────────────

class ActuCoreBundle:
    def __init__(self, cfg: dict, executor=None):
        self._plugins: list = []
        plugins_cfg = cfg.get("plugins") or {}

        # ── 卡片注册区 ────────────────────────────────────────────────────
        # 卡片是显式注册的（不扫目录），每个卡片一个 if 块。加一个新卡片：
        #
        #   1. 写 plugins/<name>.py（或 plugins/<name>/ 包，__init__.py 里 re-export）
        #   2. 在 config.yaml 的 plugins 下加 `<name>: {enabled: true, ...}`
        #   3. 在这里加：
        #
        #        if plugins_cfg.get("<name>", {}).get("enabled", False):
        #            from plugins.<name> import XPlugin
        #            self._plugins.append(XPlugin(plugins_cfg["<name>"], executor))
        #            log.info("XPlugin loaded")
        #
        # 需要 ROS 命名空间的卡片（topic 里要带机器人名）多一步，参照
        # perception/main.py 里 vop 的写法：namespace 为空时用
        # re.sub(r"[^a-zA-Z0-9_]", "_", socket.gethostname()) 兜底。
        #
        # 卡片契约（PREFIX 不能含下划线、action.enum 必须含 "info" 等）见 README.md。
        # ──────────────────────────────────────────────────────────────────

        if plugins_cfg.get("vla", {}).get("enabled", False):
            from plugins.vla import VLAPlugin
            self._plugins.append(VLAPlugin(plugins_cfg["vla"], executor))
            log.info("VLAPlugin loaded")

        if plugins_cfg.get("navi", {}).get("enabled", False):
            from plugins.navi import NaviPlugin
            self._plugins.append(NaviPlugin(plugins_cfg["navi"], executor))
            log.info("NaviPlugin loaded")

        if not self._plugins:
            log.info("no cards enabled — ActuCore is running as an empty MCP host")

    def get_all_tools(self) -> list:
        """Every card's schema. One broken card must not take the rest with it.

        `tools/list` is not a call against one card — it is how agent-core learns
        that any card exists at all, and what its ports are. So an exception
        raised while building one card's schema used to empty the whole bundle:
        agent-core got an RPC error, kept the cards it already knew, and showed
        them with no input and no output ports. That reads as a canvas problem,
        and the traceback is in *this* process's log, which is not where anyone
        looks first. Seen on Tianyi.

        Nothing here can repair the broken card, and pretending otherwise would
        be worse — so it is dropped, loudly, and the others are served.
        """
        tools = []
        for p in self._plugins:
            try:
                built = list(p.get_tools())
            except Exception:      # noqa: BLE001 — one card's schema, not the bundle's
                log.exception("card %s failed to build its schema; serving the rest "
                              "without it", getattr(p, "PREFIX", p))
                continue
            for t in built:
                full_name = t['name'] if t['name'] == p.PREFIX else f"{p.PREFIX}_{t['name']}"
                tools.append({**t, "name": full_name})
        return tools

    def dispatch(self, full_name: str, args: dict) -> dict | None:
        prefix, sep, tool_name = full_name.partition("_")
        name = tool_name if sep else prefix
        for p in self._plugins:
            if p.PREFIX == prefix:
                return p.dispatch(name, args)
        return None


# ── MCP HTTP server ───────────────────────────────────────────────────────────

_bundle: ActuCoreBundle | None = None


def make_handler():
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            if args and "/sse" in str(args[0]):
                return
            log.debug(f"{self.address_string()} {fmt % args}")

        def _send(self, status: int, body: str):
            encoded = body.encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(encoded)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type, Accept")
            self.end_headers()
            self.wfile.write(encoded)

        def do_GET(self):
            if self.path.split("?")[0] == "/sse":
                # SSE streaming endpoint for ACP completion events
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "keep-alive")
                self.send_header("Access-Control-Allow-Origin", "*")
                self.end_headers()

                client_queue = _queue.Queue(maxsize=64)
                with _sse_lock:
                    _sse_clients.append(client_queue)
                try:
                    while True:
                        try:
                            data = client_queue.get(timeout=30)
                            self.wfile.write(f"data: {data}\n\n".encode())
                            self.wfile.flush()
                        except _queue.Empty:
                            # keep-alive ping
                            self.wfile.write(b": ping\n\n")
                            self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, OSError):
                    pass
                finally:
                    with _sse_lock:
                        if client_queue in _sse_clients:
                            _sse_clients.remove(client_queue)
                return
            self.send_response(404)
            self.end_headers()

        def do_OPTIONS(self):
            self.send_response(204)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type, Accept")
            self.end_headers()

        def do_POST(self):
            length = int(self.headers.get("Content-Length", 0))
            raw = self.rfile.read(length)

            try:
                rpc = json.loads(raw)
            except Exception as e:
                self._send(200, json.dumps({"jsonrpc": "2.0", "id": None,
                                            "error": {"code": -32700, "message": f"Parse error: {e}"}}))
                return

            rid    = rpc.get("id")
            method = rpc.get("method", "")
            params = rpc.get("params") or {}

            if rid is None:
                self.send_response(202); self.end_headers(); return

            def ok(result):
                self._send(200, json.dumps({"jsonrpc": "2.0", "id": rid, "result": result}))

            def err(code, msg):
                self._send(200, json.dumps({"jsonrpc": "2.0", "id": rid, "error": {"code": code, "message": msg}}))

            is_vla_config = False
            try:
                if method == "initialize":
                    log.debug(f"[mcp] initialize request from client")
                    ok({"protocolVersion": "2024-11-05", "capabilities": {"tools": {}},
                        "serverInfo": {"name": "actucore-bundle", "version": "1.0.0"}})
                elif method == "tools/list":
                    ok({"tools": _bundle.get_all_tools()})
                elif method == "tools/call":
                    name   = params.get("name", "")
                    args   = params.get("arguments") or {}
                    # info action is heartbeat probe — log at DEBUG to reduce noise
                    is_info = isinstance(args, dict) and args.get('action') == 'info'
                    prefix, sep, suffix = name.partition("_") if isinstance(name, str) else (None, None, None)
                    is_vla_config = (prefix == "vla" and isinstance(args, dict)
                                     and (args.get("action") or (suffix if sep else prefix)) == "config")
                    log_payload = not is_info and not is_vla_config
                    if log_payload:
                        log.info(f"[mcp] tools/call: {name}({_brief(args)})")
                    result = _bundle.dispatch(name, args)
                    if result is None:
                        err(-32601, f"Unknown tool: {name}")
                    else:
                        if log_payload:
                            log.info(f"[mcp] tools/call result: {json.dumps(result)[:200]}")
                        ok({"content": [{"type": "text", "text": json.dumps(result)}]})
                else:
                    err(-32601, f"Method not found: {method}")
            except BrokenPipeError:
                log.debug(f"Client disconnected before response")
            except Exception as e:
                if is_vla_config:
                    # Exceptions can interpolate individual values or dump the entire config.
                    secrets = set()
                    for key in ("api_key", "endpoint"):
                        value = args.get(key)
                        if value is not None and not isinstance(value, str):
                            message = f"{key} must be a string"
                            break
                        if value:
                            secrets.update((value, repr(value)[1:-1], json.dumps(value)[1:-1],
                                            json.dumps(value, ensure_ascii=False)[1:-1]))
                    else:
                        message = str(e)
                        for value in sorted(secrets, key=len, reverse=True):
                            message = message.replace(value, "[redacted]")
                        # Bound the diagnostic and omit even a truncated dict/JSON dump.
                        message = re.sub(r"\{.*\}|\{.*", "[redacted]", message[:_LOG_ARG_CHARS], flags=re.S)
                    # Retain call sites, not the original exception, its cause or its notes.
                    safe = Exception(f"{type(e).__name__}: {message}")
                    log.error("VLA config RPC failed: %s", safe, exc_info=(Exception, safe, e.__traceback__))
                else:
                    log.error(f"RPC error: {e}", exc_info=True)
                    message = str(e)
                try:
                    err(-32603, message)
                except BrokenPipeError:
                    pass

    return Handler


# ── Entry point ───────────────────────────────────────────────────────────────


def _start_registration(mcp_port: int, name: str, category: str):
    """Register this service with agent-core in a background thread, then heartbeat every 30s."""
    import urllib.request as _urllib
    import ssl as _ssl
    agent_core_url = os.environ.get("AGENT_CORE_URL", "https://localhost:15678")
    _ctx = _ssl.create_default_context()
    _ctx.check_hostname = False
    _ctx.verify_mode = _ssl.CERT_NONE
    payload = json.dumps({
        "name": name,
        "url":  f"http://localhost:{mcp_port}/mcp",
        "category": category,
    }).encode()
    def _run():
        import time as _t
        # Log transitions, plus a slow keepalive. A 30s heartbeat that says "ok"
        # every time is 92 of this container's 115 log lines — it crowds out the
        # plugin errors that are the only reason to read this log at all.
        #
        # But edges alone are not enough either, and that was a real loss when
        # this first shipped: every "ok" line used to double as proof the thread
        # was alive, so a wedged register thread showed up as the log going
        # quiet. With edges only, quiet *is* the healthy state, and "fine" and
        # "dead" look identical. The slow line keeps that signal at 1/60th the
        # cost — two lines an hour instead of 120.
        healthy = None
        last_alive = 0.0
        while True:
            try:
                req = _urllib.Request(
                    f"{agent_core_url}/api/mcp", data=payload,
                    headers={"Content-Type": "application/json"}, method="POST",
                )
                with _urllib.urlopen(req, timeout=3, context=_ctx):
                    now = _t.monotonic()
                    if healthy is not True:
                        log.info(f"[register] heartbeat ok → {agent_core_url}"
                                 + ("" if healthy is None else " (recovered)"))
                        healthy = True
                        last_alive = now
                    elif now - last_alive >= REGISTER_ALIVE_INTERVAL_S:
                        last_alive = now
                        log.info(f"[register] still registered → {agent_core_url}")
                _t.sleep(30)
            except Exception as e:
                # Every failure is logged: a flapping link is a real symptom and
                # collapsing it would hide how often it drops.
                log.warning(f"[register] failed: {e}, retrying in 5s")
                healthy = False
                _t.sleep(5)
    threading.Thread(target=_run, daemon=True, name="register").start()


#: Consecutive immediate InvalidHandle raises tolerated before giving up.
#: One raise is a race; a handle that is permanently invalid raises on every
#: call, and retrying it forever is a silent busy loop with a healthy-looking
#: service in front of it.
_SPIN_RETRY_LIMIT = 20


def _spin_executor(executor):
    """Spin, tolerating the teardown race, but never hiding a wedged executor.

    Humble can have a take already queued on a node that just left the
    executor, so `spin()` raises `InvalidHandle` once and is fine on the next
    call. That is a transient and worth absorbing.

    What must not be absorbed is the other case. An `InvalidHandle` that comes
    back immediately, every time, means a handle in the executor is dead for
    good — which is what a plugin tearing down in the wrong order produces, and
    the whole ROS layer stops with the HTTP server still answering. Retrying
    that forever converts a crash into an invisible outage. So the retry is
    bounded: spin that survives a second resets the budget, and exhausting it
    re-raises so the container restarts loudly.
    """
    from rclpy.exceptions import InvalidHandle

    failures = 0
    last_warn_s = 0.0
    while True:
        t0 = time.monotonic()
        try:
            executor.spin()
            return
        except InvalidHandle:
            now = time.monotonic()
            if now - t0 >= 1.0:
                # Real work happened in between; this is a fresh transient.
                failures = 0
            failures += 1
            if failures > _SPIN_RETRY_LIMIT:
                log.error(
                    "ROS executor raised InvalidHandle %d times without making "
                    "progress; a handle is permanently dead (plugin teardown "
                    "order). Not retrying — the ROS layer is down and the "
                    "process must not pretend otherwise.",
                    failures, exc_info=True,
                )
                raise
            if failures == 1 or now - last_warn_s >= 5.0:
                log.warning(
                    "ROS handle retired during callback dispatch (%d/%d); resuming executor",
                    failures, _SPIN_RETRY_LIMIT,
                    exc_info=(failures == 1),
                )
                last_warn_s = now
            if failures >= 3:
                time.sleep(min(0.2, 0.02 * (failures - 2)))


def main():
    global _bundle

    cfg      = _load_config()
    mcp_port = int(cfg.get("mcp_port", 15730))

    plugins_cfg = cfg.get("plugins") or {}
    enabled = [k for k, v in plugins_cfg.items() if isinstance(v, dict) and v.get("enabled")]
    log.info(f"actucore bundle starting, mcp_port={mcp_port}")
    log.info(f"config: cards enabled={enabled or '(none)'}")

    os.environ.setdefault("RCUTILS_LOGGING_SEVERITY_THRESHOLD", "50")
    os.environ.setdefault("ROS_LOG_LEVEL", "WARN")

    rclpy.init()
    executor = rclpy.executors.MultiThreadedExecutor()
    _bundle  = ActuCoreBundle(cfg, executor)

    spin_thread = threading.Thread(target=_spin_executor, args=(executor,), daemon=True, name="actucore_spin")
    spin_thread.start()

    _start_registration(mcp_port, "ActuCore", "actucore")

    server = ThreadingHTTPServer(("", mcp_port), make_handler())
    log.info(f"MCP server → http://0.0.0.0:{mcp_port}")

    def _shutdown(signum, frame):
        log.info(f"signal {signum}, shutting down")
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, _shutdown)
    signal.signal(signal.SIGINT, _shutdown)

    try:
        server.serve_forever()
    finally:
        # 关机顺序是有讲究的：spin 线程还停在 `executor.spin()` 里面（rclpy 的 C++
        # 代码里）时，解释器一旦开始 finalize，就会 `terminate called without an
        # active exception` → `Fatal Python error: Aborted`，容器退出码 134。
        # 天轶上每次 SIGTERM 都会这样，日志里累计 13 次。
        #
        # `executor.shutdown()` 会让 `spin()` 返回，所以在 `rclpy.shutdown()` 之前
        # 把线程 join 掉 —— 让 C++ 那边在解释器还活着的时候退干净。超时是兜底：
        # 关不干净也不能把关机卡死，daemon 线程本来就会被强制收走。
        executor.shutdown()
        spin_thread.join(timeout=5.0)
        if spin_thread.is_alive():
            log.warning("spin thread did not stop within 5s; shutting down anyway")
        rclpy.shutdown()


if __name__ == "__main__":
    main()
