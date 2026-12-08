"""Builder — shells out to the repos' existing build scripts.

Build output is streamed to a file on disk as it is produced, rather than
buffered in memory until the process exits. That is what makes the dashboard's
live log tailing possible, and it means a build that hangs or is killed still
leaves behind everything it printed up to that point — which is exactly what is
needed to diagnose it.
"""

import asyncio
import json
import logging
import os
import re
import signal
import subprocess
import time
from pathlib import Path

from .config import Config
from .models import DEFAULT_JP_VERSION, BuildResult, BuildTarget, build_label

logger = logging.getLogger(__name__)

# Image reference markers, per build script. All three scripts print the ref in
# their own wording, so each has to be matched explicitly:
#
#   build_core.sh:36         Image : <ref>
#   build_perception.sh:87   Image  : <ref>            (two spaces)
#   both, on success         Done. Image pushed: <ref>
#                            Done. Image built locally: <ref>
#   driver build.sh:257      构建 <name>  →  <ref>
#   driver build.sh:302      完成：<ref>
#
# Completion markers come first: they mean the build actually finished, whereas
# the declared-target lines are printed before it runs.
COMPLETION_PATTERNS = (
    re.compile(r"完成\s*[:：]\s*(\S+)"),
    re.compile(r"Done\.\s*Image pushed:\s*(\S+)"),
    re.compile(r"Done\.\s*Image built locally:\s*(\S+)"),
)
DECLARED_PATTERNS = (
    re.compile(r"构建\s+.*?[→>]\s*(\S+)"),
    re.compile(r"Image\s*:\s*(\S+)"),
)
# Last-resort match on the tag shape itself: release.YYMMDD.<7-hex>. Distinctive
# enough to be a safe backstop, so a future wording change in any build script
# degrades to this instead of silently losing the ref again — which is exactly
# how the driver script's output went unnoticed.
REF_SHAPE_PATTERN = re.compile(
    r"(?<![\w./:-])"
    r"([\w.\-]+(?::\d+)?(?:/[\w.\-]+)+:release\.\d{6}\.[0-9a-f]{7,40}(?:-amd64|-jetson-jp[0-9.]+)?)(?![\w.-])"
)

# How much of a failed build's log to carry to the PR comment. Generous on
# purpose: a build failure is diagnosed from the log, and 80 lines routinely cut
# off above the actual error — a failing `pip install` or `apt-get` prints
# hundreds of lines after it. `comments.format_build_result` trims to whatever
# GitHub's comment limit leaves, so these bounds only need to be larger than
# that limit can hold; reading further would always be discarded.
LOG_TAIL_LINES = 4000
READ_CHUNK = 8192
# Bytes read from each end of a large log when scanning for the image tag.
# Covers "Image :" at the head and "Done. ..." at the tail without loading a
# multi-megabyte docker build log into memory.
SCAN_WINDOW = 256 * 1024
# Bytes read from the end when building the tail for the PR comment.
TAIL_WINDOW = 512 * 1024


def _build_env(config: Config) -> dict[str, str]:
    """Construct environment variables for the build scripts."""
    env = os.environ.copy()
    env["REGISTRY"] = config.registry
    env["REGISTRY_USER"] = config.registry_user
    env["REGISTRY_PASSWORD"] = config.registry_password
    env["IMAGE_NAMESPACE"] = config.image_namespace
    env["MIRROR"] = config.mirror
    env["IMAGE_NAMESPACE_DRIVERS"] = config.image_namespace_drivers
    env["DEBIAN_FRONTEND"] = "noninteractive"
    if config.resource_center_url:
        env["RESOURCE_CENTER_URL"] = config.resource_center_url
    if config.resource_center_api_key:
        env["RESOURCE_CENTER_API_KEY"] = config.resource_center_api_key
    return env


def _git_short_sha(worktree: Path) -> str:
    """Return the checked-out worktree SHA used by Driver build.sh for its tag."""
    try:
        proc = subprocess.run(
            ["git", "-C", str(worktree), "rev-parse", "--short=7", "HEAD"],
            check=True, capture_output=True, text=True, timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return ""
    value = proc.stdout.strip().lower()
    return value if re.fullmatch(r"[0-9a-f]{7,40}", value) else ""


def _valid_amd64_image_ref(image_ref: str, config: Config, commit: str) -> bool:
    """Require the exact PiPER repository and the checked-out commit's AMD64 tag."""
    full_ref, tag = split_image_ref(image_ref)
    repository = full_ref[:-(len(tag) + 1)] if tag else ""
    expected_repository = (
        f"{(config.registry or 'local').rstrip('/')}/"
        f"{config.image_namespace_drivers.strip('/')}/agilex/piper"
    )
    return repository == expected_repository and bool(
        re.fullmatch(rf"release\.\d{{6}}\.{re.escape(commit)}-amd64", tag)
    )

async def _verify_registry_digest(image_ref: str, config: Config) -> tuple[str, str]:
    """Resolve this exact Registry tag and independently verify its digest/platform."""
    async def inspect(template: str, ref: str = image_ref) -> tuple[bytes, str]:
        proc = None
        try:
            proc = await asyncio.create_subprocess_exec(
                "docker", "buildx", "imagetools", "inspect",
                "--format", template, ref,
                stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                env=_build_env(config),
            )
            stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=60)
        except asyncio.CancelledError:
            if proc is not None and proc.returncode is None:
                proc.kill()
                await proc.wait()
            raise
        except (OSError, asyncio.TimeoutError) as exc:
            if proc is not None and proc.returncode is None:
                proc.kill()
                await proc.wait()
            return b"", f"Registry inspection failed: {type(exc).__name__}"
        if proc.returncode != 0:
            return b"", f"Registry inspection failed (exit {proc.returncode})"
        return stdout, ""

    raw, error = await inspect("{{json .Manifest}}")
    if error:
        return "", error
    try:
        manifest = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        return "", "Registry inspection returned invalid manifest JSON"
    digest = manifest.get("digest") if isinstance(manifest, dict) else None
    if not isinstance(digest, str) or not re.fullmatch(r"sha256:[0-9a-f]{64}", digest):
        return "", "Registry inspection did not return a valid manifest digest"
    repository = image_ref.split("@", 1)[0] if "@" in image_ref else image_ref.rsplit(":", 1)[0]
    image_digest = digest
    descriptors = manifest.get("manifests")
    if isinstance(descriptors, list):
        runnable = [
            item for item in descriptors if isinstance(item, dict)
            and (item.get("annotations") or {}).get("vnd.docker.reference.type") != "attestation-manifest"
        ]
        if len(runnable) != 1:
            return "", "Registry image must contain only linux/amd64"
        platform = runnable[0].get("platform") or {}
        if platform.get("os") != "linux" or platform.get("architecture") != "amd64":
            return "", "Registry image must contain only linux/amd64"
        image_digest = runnable[0].get("digest", "")
        if not isinstance(image_digest, str) or not re.fullmatch(r"sha256:[0-9a-f]{64}", image_digest):
            return "", "Registry image manifest has no valid digest"
    # Inspect the config by immutable digest rather than the mutable tag.
    raw, error = await inspect("{{json .Image}}", f"{repository}@{image_digest}")
    if error:
        return "", error
    try:
        image = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        return "", "Registry inspection returned invalid image-config JSON"
    if not isinstance(image, dict) or image.get("os") != "linux" or image.get("architecture") != "amd64":
        return "", "Registry image does not independently report linux/amd64"
    return digest, ""

# ── Public build entry points ─────────────────────────────────────────────────


async def build_core(worktree: Path, config: Config, log_path: Path) -> BuildResult:
    """Build the agent-core image via deploy/build_core.sh."""
    return await _build_with_script(
        target=BuildTarget.CORE,
        driver_path=None,
        script=worktree / "deploy" / "build_core.sh",
        args=["--mirror", config.mirror],
        cwd=worktree,
        config=config,
        log_path=log_path,
    )


async def build_perception(
    worktree: Path,
    config: Config,
    log_path: Path,
    jp_version: str = DEFAULT_JP_VERSION,
) -> BuildResult:
    """Build the perception image via deploy/build_perception.sh.

    Jetson-only by construction — perception runs on Jetson hardware, so the
    script takes no `--variant`. `--jp-version` picks the base image and shows
    up in the tag as `-jetson-jp<ver>`.
    """
    return await _build_with_script(
        target=BuildTarget.PERCEPTION,
        driver_path=None,
        script=worktree / "deploy" / "build_perception.sh",
        args=[
            "--mirror", config.mirror,
            "--jp-version", jp_version,
        ],
        cwd=worktree,
        config=config,
        log_path=log_path,
        variant=jp_version,
    )


async def build_actucore(
    worktree: Path,
    config: Config,
    log_path: Path,
    jp_version: str = DEFAULT_JP_VERSION,
) -> BuildResult:
    """Build the actucore image via deploy/build_actucore.sh.

    Jetson-only by construction — execution models need the GPU, so the script
    takes no `--variant`. `--jp-version` picks the base image and shows up in
    the tag as `-jetson-jp<ver>`.
    """
    return await _build_with_script(
        target=BuildTarget.ACTUCORE,
        driver_path=None,
        script=worktree / "deploy" / "build_actucore.sh",
        args=[
            "--mirror", config.mirror,
            "--jp-version", jp_version,
        ],
        cwd=worktree,
        config=config,
        log_path=log_path,
        variant=jp_version,
    )


async def build_driver(
    worktree: Path, driver_path: str, config: Config, log_path: Path,
    cpu_arch: str = "arm64",
) -> BuildResult:
    """Build one driver image; preserve the legacy ARM64 invocation."""
    env_overrides = {"IMAGE_NAMESPACE": config.image_namespace_drivers}
    args = ["--mirror", config.mirror]
    script = worktree / "build.sh"
    if cpu_arch != "arm64":
        if cpu_arch != "amd64" or driver_path != "agilex/piper":
            message = "Unsupported driver/CPU architecture combination"
            _write_log(log_path, message)
            return BuildResult(BuildTarget.DRIVER, driver_path, False, "", message,
                               log_path=str(log_path), variant=cpu_arch)
        # Older scripts interpret unknown flags as target names.
        try:
            supports_arch = "--arch)" in script.read_text(encoding="utf-8")
        except (OSError, UnicodeError):
            supports_arch = False
        if not supports_arch:
            message = "Driver build.sh lacks --arch support; upgrade the Driver first"
            _write_log(log_path, message)
            return BuildResult(BuildTarget.DRIVER, driver_path, False, "", message,
                               log_path=str(log_path), variant=cpu_arch)
        args += ["--arch", cpu_arch]
        env_overrides["PUSH_ENABLED"] = "true" if config.push_enabled else "false"
    args.append(driver_path)
    result = await _build_with_script(
        target=BuildTarget.DRIVER,
        driver_path=driver_path,
        script=script,
        args=args,
        cwd=worktree,
        config=config,
        log_path=log_path,
        env_overrides=env_overrides,
        variant=cpu_arch if cpu_arch != "arm64" else "",
    )
    if cpu_arch != "amd64" or not result.success:
        return result

    commit = _git_short_sha(worktree)
    if not commit or not _valid_amd64_image_ref(result.image_tag, config, commit):
        result.success = False
        result.image_tag = ""
        result.log_tail += "\n[agent] AMD64 build did not complete with the exact expected PiPER image reference."
        return result

    claimed = re.findall(
        r"^Verified registry digest: (sha256:[0-9a-f]{64})$", result.log_tail, re.M
    )
    if not claimed:
        if config.push_enabled and config.registry and config.registry_user and config.registry_password:
            result.success = False
            result.image_tag = ""
            result.log_tail += "\n[agent] AMD64 publication was requested but no push digest was returned."
        return result

    registry_digest, error = await _verify_registry_digest(result.image_tag, config)
    if error or registry_digest != claimed[-1]:
        result.success = False
        result.image_tag = ""
        reason = error or "Registry digest does not match the Driver's push result"
        result.log_tail += f"\n[agent] AMD64 Registry verification failed: {reason}"
        return result
    result.registry_digest = registry_digest
    return result

async def _build_with_script(
    target: BuildTarget,
    driver_path: str | None,
    script: Path,
    args: list[str],
    cwd: Path,
    config: Config,
    log_path: Path,
    env_overrides: dict[str, str] | None = None,
    variant: str = "",
) -> BuildResult:
    label = build_label(target, driver_path, variant)

    if not script.exists():
        message = f"{script.name} not found in worktree"
        _write_log(log_path, message)
        return BuildResult(
            target=target,
            driver_path=driver_path,
            success=False,
            image_tag="",
            log_tail=message,
            log_path=str(log_path),
            variant=variant,
        )

    env = _build_env(config)
    if env_overrides:
        env.update(env_overrides)

    started = time.monotonic()
    success, timeout_kind, _returncode = await _run_build(
        ["bash", str(script), *args],
        cwd=str(cwd),
        env=env,
        timeout=config.build_timeout_seconds,
        idle_timeout=config.build_idle_timeout_seconds,
        log_path=log_path,
        label=label,
    )
    duration = time.monotonic() - started

    image_tag = _extract_image_tag(
        log_path, completion_only=target == BuildTarget.DRIVER and variant == "amd64"
    )
    if target == BuildTarget.DRIVER and variant == "amd64" and success:
        if not image_tag.endswith("-amd64"):
            success = False
            logger.error("AMD64 build returned no AMD64 image reference: %s", image_tag)
            with log_path.open("ab") as log:
                log.write(b"\nAMD64 build returned no valid AMD64 image reference.\n")
    return BuildResult(
        target=target,
        driver_path=driver_path,
        success=success,
        image_tag=image_tag if success or variant != "amd64" else "",
        log_tail=_read_tail(log_path),
        log_path=str(log_path),
        variant=variant,
        duration_seconds=duration,
        timeout_kind=timeout_kind,
    )


# ── Process execution ─────────────────────────────────────────────────────────


async def run_logged(
    cmd: list[str],
    cwd: str,
    env: dict[str, str],
    timeout: int,
    idle_timeout: int,
    log_path: Path,
    label: str,
    what: str = "Build",
    append: bool = False,
) -> tuple[bool, str, int | None]:
    """Run a child process, streaming its output to `log_path`.

    Builds are the original caller; `tester.py` reuses it to drive `docker run`.
    `what` is a capitalised noun ("Build", "Test run") used only in the log
    lines. Everything below is the same discipline either way, and it exists
    because each piece of it was a separate incident; do not reimplement it in
    a second module.

    Returns `(success, timeout_kind, returncode)`, where `timeout_kind` is `""`
    for a run that ended on its own, `"idle"` for one killed for going quiet,
    and `"cap"` for one killed by the absolute bound. `returncode` is `None`
    for a killed run; builds ignore it, but pytest's exit code distinguishes
    "tests failed" (1) from "could not collect" (3/4) and "collected nothing"
    (5), which are very different things to report on a PR.

    Two bounds, because "too slow" and "stuck" are different failures:

    - `idle_timeout` — time since the last byte of output. This is the one that
      catches a real hang, and the one that should normally fire: a live docker
      build prints buildx progress, compiler lines, layer exports. A wedged one
      (network read, lock) prints nothing at all.
    - `timeout` — total wall clock, as a backstop for a build that prints
      forever without finishing.

    The wall clock alone used to be the only bound, and it killed a build that
    was compiling openfst one file at a time, output flowing the whole way —
    then reported it on the PR as a build failure. Slowness is not a hang.

    The subprocess is killed on both timeout and cancellation. Cancellation
    matters because the whole-job timeout cancels this coroutine from the
    outside — without the explicit kill, `docker build` would keep running
    orphaned, holding the build cache and CPU for the retry to contend with.
    """
    logger.info(f"{what} starting — {label}: {' '.join(cmd[:3])}... (cwd={cwd})")
    log_path.parent.mkdir(parents=True, exist_ok=True)

    # start_new_session puts the child in its own process group so the whole
    # build tree (bash -> docker -> buildx) dies with it, not just bash.
    #
    # stdin is /dev/null because nothing here can answer a prompt: inheriting the
    # agent's stdin would let a `read` in a build script block until the build
    # timeout instead of failing immediately.
    proc = await asyncio.create_subprocess_exec(
        *cmd,
        cwd=cwd,
        env=env,
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
        start_new_session=True,
    )

    # buffering=0 so a reader tailing this file sees output as it is produced
    # rather than one block per flush.
    #
    # `append` is for callers that put several steps in one log — the test
    # stage pulls the image and then runs pytest, and truncating between them
    # would throw away the pull output that explains a slow start.
    log_file = open(log_path, "ab" if append else "wb", buffering=0)

    started = time.monotonic()
    last_output = started

    async def pump_and_wait() -> int:
        """Copy the child's output to disk until EOF, then reap it.

        Fixed-size chunks rather than readline(): StreamReader.readline()
        raises ValueError once a line exceeds the stream limit (64 KiB by
        default), and docker build output can contain very long single lines.

        Every chunk stamps `last_output` — that timestamp is the liveness
        signal the idle bound below is built on.

        The reap is inside the timed region deliberately — a process that
        closes stdout without exiting would otherwise hang past the timeout.
        """
        nonlocal last_output
        while True:
            chunk = await proc.stdout.read(READ_CHUNK)
            if not chunk:
                break
            last_output = time.monotonic()
            log_file.write(chunk)
        return await proc.wait()

    task = asyncio.create_task(pump_and_wait())

    try:
        # Waits for whichever bound expires first, then re-checks: output that
        # arrives while waiting moves the idle deadline, so a slow-but-alive
        # build keeps extending its own lease.
        while True:
            now = time.monotonic()
            idle_left = idle_timeout - (now - last_output)
            cap_left = timeout - (now - started)
            if idle_left <= 0 or cap_left <= 0:
                quiet_for = int(now - last_output)
                elapsed = int(now - started)
                await _terminate(proc)
                await _drain(task)
                if idle_left <= 0:
                    kind = "idle"
                    note = (
                        f"no output for {idle_timeout}s "
                        f"({elapsed:,}s into the run)"
                    )
                else:
                    kind = "cap"
                    note = (
                        f"absolute cap of {timeout}s reached; "
                        f"last output {quiet_for}s ago"
                    )
                log_file.write(f"\n[agent] {what} killed: {note}\n".encode())
                logger.error(f"{what} killed ({kind}): {label} — {note}")
                return False, kind, None
            try:
                # Shielded so a timeout or outer cancellation does not kill the
                # task mid-write; it is drained explicitly below so the partial
                # log survives.
                returncode = await asyncio.wait_for(
                    asyncio.shield(task), timeout=min(idle_left, cap_left)
                )
                break
            except asyncio.TimeoutError:
                # A bound elapsed — the loop decides which, since output may
                # have arrived in the meantime.
                continue
    except asyncio.CancelledError:
        await _terminate(proc)
        await _drain(task)
        log_file.write(f"\n[agent] {what} cancelled (agent stopping)\n".encode())
        logger.warning(f"{what} cancelled, subprocess killed: {label}")
        raise
    finally:
        # Closed after the task is drained, so the partial log is flushed even
        # when the build was killed.
        log_file.close()

    success = returncode == 0
    took = time.monotonic() - started
    if success:
        logger.info(f"{what} succeeded in {took:.0f}s: {label}")
    else:
        logger.error(f"{what} failed (rc={returncode}) after {took:.0f}s: {label}")
    return success, "", returncode


# The build path still calls it by its old name. Keeping the alias means this
# extraction changes no builder behaviour and no builder call sites.
_run_build = run_logged


async def _drain(task: asyncio.Task):
    """Let the pump finish writing whatever the child already emitted.

    Shielded and bounded: we are often already being cancelled here, and an
    unshielded await would abort immediately and lose the tail of the log.
    """
    try:
        await asyncio.wait_for(asyncio.shield(task), timeout=5)
    except (asyncio.TimeoutError, asyncio.CancelledError):
        task.cancel()
    except Exception:
        # The pump itself failed; the log is whatever made it to disk.
        pass


async def _terminate(proc: asyncio.subprocess.Process):
    """Kill a build subprocess and its process group, then reap it."""
    if proc.returncode is not None:
        return

    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        try:
            proc.kill()
        except ProcessLookupError:
            return

    try:
        await asyncio.wait_for(asyncio.shield(proc.wait()), timeout=10)
    except (asyncio.TimeoutError, asyncio.CancelledError):
        pass


# ── Log file helpers ──────────────────────────────────────────────────────────


def _write_log(log_path: Path, text: str):
    """Write a one-off message as the whole log (used for pre-flight errors)."""
    try:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text(text + "\n")
    except OSError as e:
        logger.warning(f"Failed to write log {log_path}: {e}")


def _read_tail(log_path: Path, lines: int = LOG_TAIL_LINES) -> str:
    """Last N lines of a log, for the PR comment."""
    try:
        size = log_path.stat().st_size
        with open(log_path, "rb") as f:
            if size > TAIL_WINDOW:
                f.seek(size - TAIL_WINDOW)
                # Drop the first (probably partial) line after seeking.
                f.readline()
            data = f.read()
    except OSError:
        return ""
    text = data.decode("utf-8", errors="replace")
    parts = text.splitlines()
    return "\n".join(parts[-lines:])


def _extract_image_tag(log_path: Path, *, completion_only: bool = False) -> str:
    """Pull the built image reference out of a build log.

    Scans the head and tail rather than the whole file: the ref is printed
    before the build starts and again on completion, never only in the middle.
    """
    try:
        size = log_path.stat().st_size
        with open(log_path, "rb") as f:
            if size <= 2 * SCAN_WINDOW:
                head = f.read()
                tail = b""
            else:
                head = f.read(SCAN_WINDOW)
                f.seek(size - SCAN_WINDOW)
                tail = f.read(SCAN_WINDOW)
    except OSError:
        return ""

    head_text = head.decode("utf-8", errors="replace")
    tail_text = tail.decode("utf-8", errors="replace")

    # Completion markers first — they mean the build finished. Tail before head,
    # since that is where a completion line lands.
    for pattern in COMPLETION_PATTERNS:
        for text in (tail_text, head_text):
            m = pattern.search(text)
            if m:
                return m.group(1)

    if completion_only:
        return ""

    # Then the declared target, printed before the build ran.
    for pattern in DECLARED_PATTERNS:
        for text in (head_text, tail_text):
            m = pattern.search(text)
            if m:
                return m.group(1)

    # Backstop: anything shaped like a release ref. Last match wins, because
    # later mentions ("pushing <ref>") come from further along the build.
    matches = REF_SHAPE_PATTERN.findall(tail_text) or REF_SHAPE_PATTERN.findall(
        head_text
    )
    if matches:
        logger.info("Image ref recovered by shape match — build script wording may have changed")
        return matches[-1]

    return ""


def split_image_ref(ref: str) -> tuple[str, str]:
    """Split a full image reference into (ref, tag).

    Splitting on the last colon would break on a registry port
    (`host:5000/img`), so only a colon after the final `/` counts.
    """
    if not ref:
        return "", ""
    last_slash = ref.rfind("/")
    colon = ref.rfind(":")
    if colon > last_slash:
        return ref, ref[colon + 1:]
    return ref, ""


def container_name_from_service_yaml(yaml_text: str) -> str:
    """Read the container_name a service fragment declares, or "".

    Only the name is needed now: run-pr-image.sh does the rest by reading the
    same fragment out of the image, so translating the whole fragment into
    `docker run` here would duplicate what compose already does.
    The name is used to tell the reviewer which container to expect.

    Also accepts a whole compose file (`services: {name: {...}}`), which is
    what agent-core ships instead of a fragment.
    """
    try:
        import yaml
        doc = yaml.safe_load(yaml_text)
    except Exception as e:
        logger.warning(f"Could not parse service.yml: {e}")
        return ""

    if not isinstance(doc, dict) or not doc:
        return ""
    if isinstance(doc.get("services"), dict) and doc["services"]:
        doc = doc["services"]
    key = next(iter(doc))
    svc = doc[key]
    if not isinstance(svc, dict):
        return ""
    return str(svc.get("container_name") or key)


def service_yaml_path(target: BuildTarget, driver_path: str | None) -> str | None:
    """Where the compose service a target runs as is declared in the checkout.

    Drivers, perception and actucore ship a `deploy/service.yml` fragment and
    are deployed the same way (Agent Core extracts it from the image and merges
    it into the host compose file).

    Core ships no fragment — it is the agent itself — but its compose template
    names the container, and run-pr-image.sh swaps a core image into that
    container in place, so the comment can offer the same command for it.
    """
    if target == BuildTarget.DRIVER and driver_path:
        return f"{driver_path}/deploy/service.yml"
    if target == BuildTarget.PERCEPTION:
        return "perception/deploy/service.yml"
    if target == BuildTarget.ACTUCORE:
        return "actucore/deploy/service.yml"
    if target == BuildTarget.CORE:
        return "agent-core/deploy/docker-compose.yml"
    return None


def read_service_yaml(worktree: Path, rel_path: str) -> str:
    """Read a `deploy/service.yml` out of the checkout, if present."""
    try:
        return (worktree / rel_path).read_text()
    except OSError:
        return ""


def log_filename(
    idx: int, target: BuildTarget, driver_path: str | None, variant: str = ""
) -> str:
    """Log filename for one build within a job: `{idx}-{safe-label}.log`.

    The variant is part of the name so two perception builds in one job are
    told apart by more than their index.
    """
    label = driver_path or target.value
    if variant:
        label = f"{label}-{variant}" if target == BuildTarget.DRIVER else f"{label}-jetson-jp{variant}"
    safe = re.sub(r"[^A-Za-z0-9._-]", "-", label)
    return f"{idx}-{safe}.log"
