#!/usr/bin/env python3
"""
Motus Remote Screen — Zero-dependency PC Standby Agent (Windows / macOS / Linux).

Runs quietly in the background on a user's PC with zero third-party packages,
no admin privileges, and no SSH. While in standby the desktop remains untouched.
When the robot connects to this screen, the agent launches an isolated fullscreen
browser window (--kiosk with a dedicated temporary --user-data-dir). When the
robot disconnects or the agent exits (Ctrl+C / SIGTERM), ONLY that browser window
and its temporary profile directory are closed and cleaned up.

TLS security model:
- Strict system CA verification is enabled by default.
- For robots using a self-signed LAN certificate, pass `--cert-sha256 <64-hex>`
  to pin the exact leaf certificate DER SHA-256 (fail-closed before any HTTP
  bytes are sent), and optionally `--spki-sha256 <base64>` so the launched
  browser trusts ONLY that exact public key via `--ignore-certificate-errors-spki-list`.
- `--insecure` is an explicit opt-in switch (default False) for temporary
  trusted-LAN debugging only.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import hmac
import http.client
import json
import os
import pathlib
import platform
import re
import shutil
import signal
import socket
import ssl
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Dict, List, Optional, Tuple

POLL_TIMEOUT_S = 25
HTTP_TIMEOUT_S = 10
POLL_HTTP_TIMEOUT_S = POLL_TIMEOUT_S + 10
UNREGISTER_TIMEOUT_S = 3
BACKOFF_MIN_S = 1.0
BACKOFF_MAX_S = 15.0

NO_BROWSER_ERROR = "未找到 Edge 或 Chrome 浏览器"
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_SPKI_B64_RE = re.compile(r"^[A-Za-z0-9+/]{43}=$")


def _log(msg: str) -> None:
    ts = time.strftime("%H:%M:%S")
    print(f"[{ts}] [屏幕代理] {msg}", flush=True)


def normalize_cert_sha256(raw: str) -> str:
    """Normalize a 64-hex SHA-256 fingerprint (stripping whitespace and colons)."""
    cleaned = re.sub(r"[\s:]+", "", (raw or "").strip()).lower()
    if not cleaned:
        return ""
    if not _HEX64_RE.match(cleaned):
        raise ValueError("无效的 --cert-sha256 指纹：必须为 64 位十六进制 SHA-256")
    return cleaned


def normalize_spki_sha256(raw: str) -> str:
    """Validate a standard Base64 SHA-256 SPKI hash (32 decoded bytes)."""
    cleaned = (raw or "").strip()
    if not cleaned:
        return ""
    if not _SPKI_B64_RE.match(cleaned):
        raise ValueError("无效的 --spki-sha256 指纹：必须为标准 Base64 编码的 32 字节 SHA-256")
    try:
        decoded = base64.b64decode(cleaned, validate=True)
    except Exception as exc:
        raise ValueError(f"无效的 --spki-sha256 Base64 编码: {exc}") from exc
    if len(decoded) != 32:
        raise ValueError("无效的 --spki-sha256 指纹：解码长度必须为 32 字节")
    return cleaned


def detect_platform() -> str:
    sys_name = platform.system().lower()
    if sys_name.startswith("win"):
        return "windows"
    if sys_name == "darwin":
        return "darwin"
    return "linux"


def _infer_browser_name(browser_path: str) -> str:
    lowered = pathlib.Path(browser_path).name.lower()
    if "edge" in lowered:
        return "msedge"
    if "chromium" in lowered:
        return "chromium"
    if "chrome" in lowered:
        return "chrome"
    stem = pathlib.Path(browser_path).stem.strip()
    return (stem or "browser")[:32]


def find_browser(explicit_path: str = "") -> Tuple[Optional[str], str]:
    """Discover Microsoft Edge, Google Chrome, or Chromium across OSes."""
    explicit = (explicit_path or "").strip()
    if explicit:
        expanded = os.path.expanduser(os.path.expandvars(explicit))
        if os.path.isfile(expanded):
            return expanded, _infer_browser_name(expanded)
        found = shutil.which(expanded)
        if found:
            return found, _infer_browser_name(found)
        return None, ""

    plat = detect_platform()
    candidates: List[str] = []

    if plat == "windows":
        env_dirs = [
            os.environ.get("ProgramFiles", r"C:\Program Files"),
            os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)"),
            os.environ.get("LocalAppData", ""),
        ]
        rel_paths = [
            os.path.join("Microsoft", "Edge", "Application", "msedge.exe"),
            os.path.join("Google", "Chrome", "Application", "chrome.exe"),
        ]
        for rel in rel_paths:
            for base in env_dirs:
                if base:
                    candidates.append(os.path.join(base, rel))
        which_names = ["msedge", "chrome", "chromium"]
    elif plat == "darwin":
        home = os.path.expanduser("~")
        candidates.extend([
            "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
            "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
            "/Applications/Chromium.app/Contents/MacOS/Chromium",
            os.path.join(home, "Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge"),
            os.path.join(home, "Applications/Google Chrome.app/Contents/MacOS/Google Chrome"),
            os.path.join(home, "Applications/Chromium.app/Contents/MacOS/Chromium"),
        ])
        which_names = ["microsoft-edge", "google-chrome", "chromium"]
    else:
        candidates.extend([
            "/usr/bin/google-chrome",
            "/usr/bin/google-chrome-stable",
            "/usr/bin/chromium",
            "/usr/bin/chromium-browser",
            "/usr/bin/microsoft-edge",
            "/usr/bin/microsoft-edge-stable",
            "/snap/bin/chromium",
        ])
        which_names = [
            "google-chrome",
            "google-chrome-stable",
            "chromium",
            "chromium-browser",
            "microsoft-edge",
            "microsoft-edge-stable",
        ]

    for path in candidates:
        if path and os.path.isfile(path):
            return path, _infer_browser_name(path)

    for name in which_names:
        found = shutil.which(name)
        if found:
            return found, _infer_browser_name(found)

    return None, ""


class PinnedHTTPSConnection(http.client.HTTPSConnection):
    """HTTPSConnection that verifies peer leaf cert DER SHA-256 before sending any HTTP bytes."""

    def __init__(self, host: str, *args: Any, pinned_sha256: str, **kwargs: Any) -> None:
        self._pinned_sha256 = pinned_sha256
        super().__init__(host, *args, **kwargs)

    def connect(self) -> None:
        super().connect()
        sock = self.sock
        if sock is None:
            raise ssl.SSLCertVerificationError("TLS socket not established")
        try:
            der_cert = sock.getpeercert(binary_form=True)
        except Exception as exc:
            self.close()
            raise ssl.SSLCertVerificationError(f"无法读取对端 TLS 证书: {exc}") from exc
        if not der_cert:
            self.close()
            raise ssl.SSLCertVerificationError("对端未提供 TLS 证书")
        actual = hashlib.sha256(der_cert).hexdigest().lower()
        if not hmac.compare_digest(actual, self._pinned_sha256):
            self.close()
            raise ssl.SSLCertVerificationError(
                f"TLS 证书指纹不匹配: 期望 {self._pinned_sha256}, 实际 {actual}"
            )


class PinnedHTTPSHandler(urllib.request.HTTPSHandler):
    """urllib HTTPSHandler enforcing leaf-certificate DER SHA-256 pinning."""

    def __init__(self, pinned_sha256: str, context: ssl.SSLContext) -> None:
        super().__init__(context=context)
        self._pinned_sha256 = pinned_sha256

    def https_open(self, req: urllib.request.Request) -> Any:
        pinned = self._pinned_sha256

        def _conn_factory(host: str, **kwargs: Any) -> PinnedHTTPSConnection:
            return PinnedHTTPSConnection(host, pinned_sha256=pinned, **kwargs)

        return self.do_open(_conn_factory, req, context=self._context)


def build_https_opener(cert_sha256: str = "", insecure: bool = False) -> urllib.request.OpenerDirector:
    """Build a urllib OpenerDirector honoring strict TLS (default), SHA-256 pin, or explicit insecure."""
    if cert_sha256:
        # CERT_NONE is used ONLY to complete the TLS handshake so PinnedHTTPSConnection
        # can verify the exact leaf DER SHA-256 before any HTTP bytes are transmitted.
        ctx = ssl.create_default_context()
        ctx.check_hostname = False
        ctx.verify_mode = ssl.CERT_NONE
        return urllib.request.build_opener(PinnedHTTPSHandler(cert_sha256, context=ctx))

    if insecure:
        ctx = ssl.create_default_context()
        ctx.check_hostname = False
        ctx.verify_mode = ssl.CERT_NONE
        return urllib.request.build_opener(urllib.request.HTTPSHandler(context=ctx))

    return urllib.request.build_opener(urllib.request.HTTPSHandler(context=ssl.create_default_context()))


def _remove_dir_with_retries(path: str, retries: int = 8, delay_s: float = 0.25) -> None:
    if not path or not os.path.exists(path):
        return
    for attempt in range(retries):
        try:
            shutil.rmtree(path)
            return
        except OSError:
            if attempt + 1 < retries:
                time.sleep(delay_s)
    # Final best-effort cleanup ignoring any still-locked files.
    shutil.rmtree(path, ignore_errors=True)


class HttpError(Exception):
    def __init__(self, status: int, body: Dict[str, Any], message: str) -> None:
        super().__init__(message)
        self.status = status
        self.body = body


class IsolatedBrowser:
    """Manages a single isolated-profile fullscreen browser process."""

    def __init__(
        self,
        explicit_browser: str = "",
        spki_sha256: str = "",
        insecure: bool = False,
    ) -> None:
        self._explicit_browser = explicit_browser
        self._spki_sha256 = spki_sha256
        self._insecure = bool(insecure)
        self._proc: Optional[subprocess.Popen] = None
        self._profile_dir: Optional[str] = None
        self._browser_name: str = ""

    @property
    def is_running(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    @property
    def browser_name(self) -> str:
        return self._browser_name

    def build_launch_args(self, browser_path: str, profile_dir: str, server_url: str, path: str) -> List[str]:
        base = server_url.rstrip("/")
        rel = path if path.startswith("/") else f"/{path}"
        target_url = f"{base}{rel}"

        args = [
            browser_path,
            f"--user-data-dir={profile_dir}",
            "--kiosk",
            "--no-first-run",
            "--no-default-browser-check",
            "--disable-infobars",
            "--autoplay-policy=no-user-gesture-required",
        ]
        if base.lower().startswith("https://"):
            if self._spki_sha256:
                args.append(f"--ignore-certificate-errors-spki-list={self._spki_sha256}")
            elif self._insecure:
                args.append("--ignore-certificate-errors")
        args.append(target_url)
        return args

    def open(self, server_url: str, path: str) -> Tuple[bool, str, str]:
        """Launch isolated fullscreen browser window. Returns (ok, browser_name, error)."""
        self.close()

        browser_path, browser_name = find_browser(self._explicit_browser)
        if not browser_path:
            if self._explicit_browser:
                return False, "", f"指定的浏览器不存在: {self._explicit_browser}"
            return False, "", NO_BROWSER_ERROR

        profile_dir = tempfile.mkdtemp(prefix="motus_screen_")
        args = self.build_launch_args(browser_path, profile_dir, server_url, path)

        popen_kwargs: Dict[str, Any] = {
            "stdin": subprocess.DEVNULL,
            "stdout": subprocess.DEVNULL,
            "stderr": subprocess.DEVNULL,
        }
        if os.name == "nt":
            popen_kwargs["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        else:
            popen_kwargs["start_new_session"] = True

        try:
            proc = subprocess.Popen(args, **popen_kwargs)
        except Exception as exc:
            _remove_dir_with_retries(profile_dir, retries=2, delay_s=0.1)
            return False, browser_name, f"启动浏览器失败: {exc}"

        self._proc = proc
        self._profile_dir = profile_dir
        self._browser_name = browser_name
        return True, browser_name, ""

    def check_exited(self) -> bool:
        """If a previously launched browser exited on its own, clean up and return True."""
        if self._proc is None:
            return False
        if self._proc.poll() is None:
            return False
        profile_dir = self._profile_dir
        self._proc = None
        self._profile_dir = None
        if profile_dir:
            _remove_dir_with_retries(profile_dir)
        return True

    def close(self) -> bool:
        """Terminate ONLY the browser process tree we spawned and remove its temp profile."""
        proc = self._proc
        profile_dir = self._profile_dir
        self._proc = None
        self._profile_dir = None

        had_proc = proc is not None
        if proc is not None:
            if proc.poll() is None:
                if os.name == "nt":
                    try:
                        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
                        subprocess.run(
                            ["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                            stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL,
                            timeout=5,
                            check=False,
                            creationflags=creationflags,
                        )
                    except Exception:
                        try:
                            proc.terminate()
                        except Exception:
                            pass
                else:
                    try:
                        os.killpg(proc.pid, signal.SIGTERM)
                    except Exception:
                        try:
                            proc.terminate()
                        except Exception:
                            pass
                    try:
                        proc.wait(timeout=3.0)
                    except subprocess.TimeoutExpired:
                        try:
                            os.killpg(proc.pid, signal.SIGKILL)
                        except Exception:
                            try:
                                proc.kill()
                            except Exception:
                                pass
            try:
                proc.wait(timeout=3.0)
            except Exception:
                pass

        if profile_dir:
            _remove_dir_with_retries(profile_dir)

        return had_proc


class ScreenAgent:
    """Zero-dependency long-polling PC standby agent."""

    def __init__(
        self,
        *,
        server: str,
        name: str,
        code: str = "",
        screen_id: str = "",
        browser_path: str = "",
        cert_sha256: str = "",
        spki_sha256: str = "",
        insecure: bool = False,
    ) -> None:
        self.server = server.strip().rstrip("/")
        self.name = (name or socket.gethostname() or "PC").strip()
        self.code = (code or "").strip()
        self.screen_id = (screen_id or "").strip()
        self.explicit_browser = (browser_path or "").strip()
        self.cert_sha256 = normalize_cert_sha256(cert_sha256)
        self.spki_sha256 = normalize_spki_sha256(spki_sha256)
        self.insecure = bool(insecure)
        self.platform = detect_platform()
        self.agent_token = ""
        self._opener = build_https_opener(cert_sha256=self.cert_sha256, insecure=self.insecure)
        self._browser = IsolatedBrowser(
            explicit_browser=self.explicit_browser,
            spki_sha256=self.spki_sha256,
            insecure=self.insecure,
        )
        self._stop_requested = False

    def request_stop(self) -> None:
        self._stop_requested = True

    def _http_json(
        self,
        method: str,
        path: str,
        payload: Optional[Dict[str, Any]] = None,
        timeout: float = HTTP_TIMEOUT_S,
    ) -> Dict[str, Any]:
        url = f"{self.server}{path}"
        headers = {"Accept": "application/json"}
        data: Optional[bytes] = None
        if payload is not None:
            data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            headers["Content-Type"] = "application/json; charset=utf-8"

        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with self._opener.open(req, timeout=timeout) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
                return json.loads(raw) if raw.strip() else {}
        except urllib.error.HTTPError as exc:
            body_dict: Dict[str, Any] = {}
            try:
                raw = exc.read().decode("utf-8", errors="replace")
                parsed = json.loads(raw) if raw.strip() else {}
                if isinstance(parsed, dict):
                    body_dict = parsed
            except Exception:
                pass
            raise HttpError(exc.code, body_dict, str(exc)) from exc

    def _register(self) -> bool:
        _, browser_name = find_browser(self.explicit_browser)
        payload: Dict[str, Any] = {
            "name": self.name,
            "code": self.code,
            "platform": self.platform,
            "browser": browser_name,
        }
        if self.screen_id:
            payload["screen_id"] = self.screen_id

        data = self._http_json("POST", "/api/screen/agent/register", payload, timeout=HTTP_TIMEOUT_S)
        if not data.get("ok"):
            err = data.get("error", "unknown")
            msg = data.get("message", err)
            if err == "invalid_pair_code":
                raise HttpError(401, data, msg)
            raise RuntimeError(msg)

        self.screen_id = str(data.get("screen_id") or self.screen_id)
        self.name = str(data.get("name") or self.name)
        self.agent_token = str(data.get("agent_token") or "")
        browser_label = browser_name or "未检测到"
        _log(
            f"已上线待机: {self.name} (screen_id={self.screen_id}, "
            f"platform={self.platform}, browser={browser_label}) — 桌面保持干净，等待连接..."
        )
        return True

    def _report_status(self, status: str, error: str = "", browser: str = "") -> None:
        if not self.screen_id or not self.agent_token:
            return
        payload: Dict[str, Any] = {
            "screen_id": self.screen_id,
            "token": self.agent_token,
            "status": status,
        }
        if error:
            payload["error"] = error
        if browser:
            payload["browser"] = browser
        try:
            self._http_json("POST", "/api/screen/agent/status", payload, timeout=HTTP_TIMEOUT_S)
        except HttpError as exc:
            if exc.status == 401:
                self.agent_token = ""
        except Exception:
            pass

    def _unregister(self) -> None:
        if not self.screen_id or not self.agent_token:
            return
        payload = {"screen_id": self.screen_id, "token": self.agent_token}
        try:
            self._http_json("POST", "/api/screen/agent/unregister", payload, timeout=UNREGISTER_TIMEOUT_S)
        except Exception:
            pass

    def _poll_once(self) -> Optional[Dict[str, Any]]:
        query = urllib.parse.urlencode({
            "screen_id": self.screen_id,
            "token": self.agent_token,
            "timeout": str(POLL_TIMEOUT_S),
        })
        data = self._http_json("GET", f"/api/screen/agent/poll?{query}", timeout=POLL_HTTP_TIMEOUT_S)
        if not data.get("ok"):
            if data.get("error") == "unauthorized":
                raise HttpError(401, data, "unauthorized")
            raise RuntimeError(str(data.get("message") or data.get("error") or "poll failed"))
        cmd = data.get("command")
        return cmd if isinstance(cmd, dict) else None

    def _handle_command(self, cmd: Dict[str, Any]) -> None:
        action = str(cmd.get("cmd") or "").strip().lower()
        if action == "open":
            path = str(cmd.get("path") or "/screen")
            _log("收到连接指令，正在启动独立全屏窗口...")
            ok, browser_name, err = self._browser.open(self.server, path)
            if ok:
                _log(f"全屏窗口已启动 ({browser_name})")
                self._report_status("opened", browser=browser_name)
            else:
                _log(f"无法打开全屏窗口: {err}")
                self._report_status("error", error=err, browser=browser_name)
        elif action == "close":
            _log("收到断开指令，正在关闭全屏窗口并恢复桌面...")
            self._browser.close()
            self._report_status("closed")
            _log("已恢复待机状态")

    def _check_manual_browser_close(self) -> None:
        if self._browser.check_exited():
            _log("检测到全屏窗口已被手动关闭，已清理临时目录并恢复待机")
            self._report_status("closed")

    def _sleep_interruptible(self, seconds: float) -> None:
        end = time.monotonic() + seconds
        while not self._stop_requested:
            remaining = end - time.monotonic()
            if remaining <= 0:
                break
            time.sleep(min(0.25, remaining))

    def run(self) -> int:
        if self.server.lower().startswith("https://"):
            if self.cert_sha256:
                _log(f"TLS 模式: 已启用证书指纹固定 (SHA-256={self.cert_sha256[:16]}...)")
            elif self.insecure:
                _log("警告: 已启用 --insecure，将跳过 HTTPS 证书校验与浏览器证书检查（仅限可信局域网临时调试）！")
            else:
                _log("TLS 模式: 严格系统 CA 校验（若机器人使用自签名证书，请提供 --cert-sha256）")

        detected_path, detected_name = find_browser(self.explicit_browser)
        if detected_path:
            _log(f"已检测到浏览器: {detected_name} ({detected_path})")
        else:
            if self.explicit_browser:
                _log(f"警告: 指定的浏览器不存在 ({self.explicit_browser})")
            else:
                _log(f"警告: {NO_BROWSER_ERROR}，待机可注册但连接时将回报错误")

        _log(f"正在连接机器人 {self.server} ...")
        backoff = BACKOFF_MIN_S

        try:
            while not self._stop_requested:
                self._check_manual_browser_close()

                if not self.agent_token:
                    try:
                        self._register()
                        backoff = BACKOFF_MIN_S
                    except HttpError as exc:
                        if exc.status == 401:
                            msg = exc.body.get("message") or "配对码无效"
                            _log(f"注册被拒绝: {msg}（请检查 --code 参数），{backoff:.0f} 秒后重试...")
                        else:
                            _log(f"注册失败 (HTTP {exc.status})，{backoff:.0f} 秒后重试...")
                        self._sleep_interruptible(backoff)
                        backoff = min(backoff * 2.0, BACKOFF_MAX_S)
                        continue
                    except Exception as exc:
                        _log(f"无法连接机器人 ({exc})，{backoff:.0f} 秒后重试...")
                        self._sleep_interruptible(backoff)
                        backoff = min(backoff * 2.0, BACKOFF_MAX_S)
                        continue

                try:
                    cmd = self._poll_once()
                    backoff = BACKOFF_MIN_S
                    if cmd is not None:
                        self._handle_command(cmd)
                    else:
                        self._check_manual_browser_close()
                except HttpError as exc:
                    if exc.status == 401:
                        _log("会话已失效（可能机器人已重启），正在自动重新注册...")
                        self.agent_token = ""
                        backoff = BACKOFF_MIN_S
                        continue
                    _log(f"轮询失败 (HTTP {exc.status})，{backoff:.0f} 秒后重试...")
                    self._sleep_interruptible(backoff)
                    backoff = min(backoff * 2.0, BACKOFF_MAX_S)
                except KeyboardInterrupt:
                    break
                except Exception as exc:
                    if self._stop_requested:
                        break
                    _log(f"网络中断 ({exc})，{backoff:.0f} 秒后重连...")
                    self._sleep_interruptible(backoff)
                    backoff = min(backoff * 2.0, BACKOFF_MAX_S)
        except KeyboardInterrupt:
            pass
        finally:
            _log("正在退出，清理浏览器窗口并注销代理...")
            self._browser.close()
            self._unregister()
            _log("已安全退出")
        return 0


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="motus_screen_agent.py",
        description="Motus 远程屏幕零依赖 PC 待机代理（后台静默待机，按需弹出独立全屏窗口，断开自动恢复桌面）。",
    )
    parser.add_argument(
        "--server",
        required=True,
        help="机器人服务地址，例如 https://192.168.1.50:8000 或 http://192.168.1.50:8000",
    )
    parser.add_argument(
        "--name",
        default=socket.gethostname() or "PC",
        help="显示在机器人上的屏幕名称（默认使用本机主机名）",
    )
    parser.add_argument(
        "--code",
        default="",
        help="屏幕配对码（若机器人启用了配对保护则必填，默认为空）",
    )
    parser.add_argument(
        "--screen-id",
        default="",
        help="可选固定 screen_id（留空则由机器人自动分配）",
    )
    parser.add_argument(
        "--browser",
        default="",
        help="可选手动指定 Edge / Chrome / Chromium 可执行文件路径",
    )
    parser.add_argument(
        "--cert-sha256",
        default="",
        help="固定机器人自签名 HTTPS 证书的 SHA-256 指纹（64 位十六进制，不匹配则拒绝连接）",
    )
    parser.add_argument(
        "--spki-sha256",
        default="",
        help="可选机器人证书 SPKI SHA-256（Base64），传递给浏览器 --ignore-certificate-errors-spki-list 仅信任该密钥",
    )
    parser.add_argument(
        "--insecure",
        action="store_true",
        default=False,
        help="显式跳过 HTTPS 证书校验（默认关闭，仅限可信局域网临时调试）",
    )
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    if not (args.server.startswith("http://") or args.server.startswith("https://")):
        _log("错误: --server 必须以 http:// 或 https:// 开头")
        return 2

    try:
        agent = ScreenAgent(
            server=args.server,
            name=args.name,
            code=args.code,
            screen_id=args.screen_id,
            browser_path=args.browser,
            cert_sha256=args.cert_sha256,
            spki_sha256=args.spki_sha256,
            insecure=args.insecure,
        )
    except ValueError as exc:
        _log(f"参数错误: {exc}")
        return 2

    def _handle_signal(signum: int, _frame: Any) -> None:
        agent.request_stop()
        raise KeyboardInterrupt()

    signal.signal(signal.SIGINT, _handle_signal)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _handle_signal)

    return agent.run()


if __name__ == "__main__":
    sys.exit(main())
