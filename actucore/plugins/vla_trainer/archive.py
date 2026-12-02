"""Inspect local M1 attempts and build deterministic, fully checked upload snapshots."""
from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
import hashlib
from heapq import nsmallest
import json
import os
from pathlib import Path
import re
import stat
import tarfile
import tempfile
from typing import BinaryIO

# Wire limits, also enforced independently by the receiving worker.
_MAX_ARCHIVE = 1 << 30
_MAX_FILE = 32 << 20
_MAX_MANIFEST = 1 << 20
_MAX_MEMBERS = 32_768
_MAX_EVENTS = 131_072
_MAX_LINE = 64 << 10
_CHUNK = 1 << 20
_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}")
_CAMERA = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}")
_SENSITIVE_TEXT = re.compile(
    r"\bbearer\b|\b(?:api[ _-]?key|token|secret|password|passwd|authorization)\s*[:=]"
    r"|\b(?:sk-|gh[pousr]_|github_pat_|eyJ)", re.IGNORECASE,
)
_OUTCOMES = ("success", "failed", "failure", "aborted", "cancelled", "canceled", "timeout", "recording", "sealing")
_RAW_STATUSES = ("valid", "invalid", "incomplete", "unvalidated", "pending", "recording", "sealing")
_IMAGE = re.compile(rf"images/({_CAMERA.pattern})/([0-9]+\.(?:jpg|jpeg|png))")
_FORMATS = {"image/jpeg": "JPEG", "image/png": "PNG"}
_F32_MAX = float.fromhex("0x1.fffffep+127")
_MS = 1_000_000
_SYSTEM_TMP = Path("/tmp")
_DIR = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
_FILE = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_NOCTTY


def _version(st):
    # atime can change because of our own reads. ctime detects writes even if mtime is restored.
    return (st.st_dev, st.st_ino, st.st_mode, st.st_nlink, st.st_size, st.st_mtime_ns, st.st_ctime_ns)


def _check_version(st, expected):
    if _version(st) != expected:
        raise ValueError("episode changed while preparing the archive")


def _root_fd(stack, path, *, staging=False):
    # Open every component, including the configured root itself; resolve() would follow links.
    path = Path(path).absolute()
    if path.anchor != "/" or ".." in path.parts:
        raise ValueError("expected an unambiguous absolute directory path")
    fd = os.open(path.anchor, _DIR)
    try:
        for part in path.parts[1:]:
            child = os.open(part, _DIR, dir_fd=fd)
            os.close(fd)
            fd = child
            if staging:
                # The snapshot is opened by name. No other uid may replace an
                # ancestor: allow sticky shared tmp, not a non-sticky writable parent.
                st = os.fstat(fd)
                if (st.st_uid not in (0, os.geteuid()) or
                        (st.st_mode & 0o022 and not st.st_mode & stat.S_ISVTX)):
                    raise ValueError("upload scratch is not a protected temporary directory")
    except BaseException:
        os.close(fd)
        raise
    stack.callback(os.close, fd)
    return fd


def _directory(stack, parent, name, checks):
    fd = os.open(name, _DIR, dir_fd=parent)
    stack.callback(os.close, fd)
    checks.append((parent, name, _version(os.fstat(fd))))
    return fd


def _entries(fd, expected, *, allow_export=False):
    # Only inspect immediate names. Never enter, open or include a LeRobot export.
    missing = set(expected)
    with os.scandir(fd) as entries:
        for entry in entries:
            if entry.name in missing:
                missing.remove(entry.name)
            elif not (allow_export and entry.name == "lerobot" and entry.is_dir(follow_symlinks=False)):
                raise ValueError("unexpected file or directory in raw episode")
    if missing:
        raise ValueError("missing file or directory in raw episode")


def _copy(parent, name, target, limit, checks):
    before = os.stat(name, dir_fd=parent, follow_symlinks=False)
    if not stat.S_ISREG(before.st_mode) or before.st_nlink != 1:
        raise ValueError("expected a regular raw file with exactly one link")
    if not 0 < before.st_size <= limit:
        raise ValueError("raw file or episode exceeds the byte budget, or is empty")
    version = _version(before)
    digest = hashlib.sha256()
    # O_NONBLOCK also covers a FIFO substituted between stat and open.
    with os.fdopen(os.open(name, _FILE, dir_fd=parent), "rb") as src:
        _check_version(os.fstat(src.fileno()), version)
        with target.open("xb") as dst:
            remaining = before.st_size
            while remaining:
                data = src.read(min(remaining, _CHUNK))
                if not data:
                    raise ValueError("raw file truncated while copying")
                dst.write(data)
                digest.update(data)
                remaining -= len(data)
            os.fchmod(dst.fileno(), 0o400)
        _check_version(os.fstat(src.fileno()), version)
    checks.append((parent, name, version))
    return before.st_size, digest.hexdigest()


def _cameras(manifest):
    cameras = manifest.get("cameras")
    if (not isinstance(cameras, dict) or not 1 <= len(cameras) <= 16
            or not all(_CAMERA.fullmatch(key) for key in cameras)
            or len({key.lower() for key in cameras}) != len(cameras)):
        raise ValueError("expected distinct M1 camera keys")
    for key, camera in cameras.items():
        if (not isinstance(camera, dict) or camera.get("cam_key") != key or
                not isinstance(camera.get("format"), str) or camera["format"] not in _FORMATS or
                camera.get("id_source") not in ("camera_map", "camera_info")):
            raise ValueError("invalid camera declaration")
        for field in ("camera_id", "role", "topic"):
            value = camera.get(field)
            if (not isinstance(value, str) or not value or value.strip() != value or not value.isprintable() or
                    (not value.startswith("/") if field == "topic" else len(value) > 256)):
                raise ValueError("invalid camera identity, role, or topic")
    if any(len({camera[field] for camera in cameras.values()}) != len(cameras)
           for field in ("camera_id", "role", "topic")):
        raise ValueError("duplicate camera identity, role, or topic")
    return cameras


def _metadata(stage, episode_id):
    manifest = json.loads((stage / "manifest.json").read_text(encoding="utf-8"))
    if (not isinstance(manifest, dict) or manifest.get("episode_id") != episode_id
            or manifest.get("raw_status") != "valid" or manifest.get("outcome") != "success"):
        raise ValueError("expected a successful, raw-valid attempt with the requested episode_id")
    _cameras(manifest)
    if any(not isinstance(manifest.get(k), str) or not manifest[k].strip() for k in ("task", "robot_type", "action_mode")):
        raise ValueError("invalid manifest metadata")
    for kind in ("state", "action"):
        names = manifest.get(kind + "_names")
        if (not isinstance(names, list) or not 1 <= len(names) <= 1024 or
                any(not isinstance(n, str) or not n.strip() for n in names) or len(names) != len(set(names))):
            raise ValueError("invalid vector names")
    if any(type(v) is not int or v <= 0 for v in (manifest.get("fps"), manifest.get("max_age_ms", 500))):
        raise ValueError("invalid frame rate or observation age")
    queue = manifest.get("queue", {})
    if (manifest.get("raw_error") or manifest.get("writer_error") or not isinstance(queue, dict) or
            not isinstance(queue.get("per_stream", {}), dict) or
            any(not isinstance(q, dict) or any(q.get(k, 0) != 0 for k in ("dropped", "dds_lost", "writer_errors"))
                for q in (queue, *queue.get("per_stream", {}).values()))):
        raise ValueError("raw has reported drops or writer errors")
    return manifest


def _preview_text(value, limit):
    if not isinstance(value, str):
        return None
    value = value.strip()
    # Do not relay paths, URLs, control characters, or recognizable credential text.
    if not value or not value.isprintable() or '/' in value or '\\' in value or _SENSITIVE_TEXT.search(value):
        return None
    return value[:limit]


def _manifest_object(pairs):
    value = dict(pairs)
    if len(value) != len(pairs):
        raise ValueError("duplicate manifest field")
    return value


def _invalid_constant(_):
    raise ValueError("invalid JSON constant")


def _recording_manifest(episode):
    name = "manifest.json"
    before = os.stat(name, dir_fd=episode, follow_symlinks=False)
    if not stat.S_ISREG(before.st_mode) or before.st_nlink != 1 or not 0 < before.st_size <= _MAX_MANIFEST:
        raise ValueError("invalid manifest file")
    version = _version(before)
    with os.fdopen(os.open(name, _FILE, dir_fd=episode), "rb") as src:
        _check_version(os.fstat(src.fileno()), version)
        raw = src.read(before.st_size + 1)
        _check_version(os.fstat(src.fileno()), version)
    if len(raw) != before.st_size:
        raise ValueError("manifest changed while reading")
    _check_version(os.stat(name, dir_fd=episode, follow_symlinks=False), version)
    return json.loads(raw.decode("utf-8"), object_pairs_hook=_manifest_object, parse_constant=_invalid_constant)


def _episode_preview(root, episode_id, version):
    row = dict(episode_id=episode_id, ready_for_upload=False, outcome=None, raw_status=None,
               task=None, robot_type=None, cameras=[], fps=None, counts={}, status="incomplete_or_invalid")
    try:
        with ExitStack() as fds:
            episode = os.open(episode_id, _DIR, dir_fd=root)
            fds.callback(os.close, episode)
            _check_version(os.fstat(episode), version)
            manifest = _recording_manifest(episode)
            if not isinstance(manifest, dict) or manifest.get("episode_id") != episode_id:
                return row
            cameras = sorted(_cameras(manifest))
            journal = os.stat("events.jsonl", dir_fd=episode, follow_symlinks=False)
            images = os.stat("images", dir_fd=episode, follow_symlinks=False)
            if not stat.S_ISREG(journal.st_mode) or journal.st_nlink != 1 or not stat.S_ISDIR(images.st_mode):
                return row
            _check_version(os.stat(episode_id, dir_fd=root, follow_symlinks=False), version)
    except (OSError, ValueError, RecursionError):
        return row

    outcome, raw_status = manifest.get("outcome"), manifest.get("raw_status")
    fps, counts = manifest.get("fps"), manifest.get("counts")
    row.update(outcome=outcome if outcome in _OUTCOMES else None,
               raw_status=raw_status if raw_status in _RAW_STATUSES else None,
               task=_preview_text(manifest.get("task"), 200), robot_type=_preview_text(manifest.get("robot_type"), 64),
               cameras=cameras, fps=fps if type(fps) is int and 0 < fps <= _MAX_EVENTS else None,
               counts={k: counts[k] for k in ("image", "state", "action")
                       if isinstance(counts, dict) and type(counts.get(k)) is int and 0 <= counts[k] <= _MAX_EVENTS})
    if (row["outcome"] is not None and outcome not in ("recording", "sealing") and raw_status == "valid"
            and not (manifest.get("raw_error") or manifest.get("writer_error"))):
        row.pop("status")
        row["ready_for_upload"] = outcome == "success"
    return row


def list_episodes(recording_root: Path, limit: int = 200) -> dict:
    """List up to 200 IDs in ascending order; readiness is only a metadata preflight."""
    if type(limit) is not int or limit < 0:
        raise ValueError("limit must be a nonnegative integer")
    limit = min(limit, 200)
    with ExitStack() as fds:
        try:
            root = _root_fd(fds, recording_root)
        except FileNotFoundError:
            return dict(episodes=[], total=0, truncated=False)
        total = 0

        def candidates(entries):
            nonlocal total
            for entry in entries:
                if not _ID.fullmatch(entry.name):
                    continue
                try:
                    if not entry.is_dir(follow_symlinks=False):
                        continue
                    info = entry.stat(follow_symlinks=False)
                except OSError:
                    continue  # a child that disappears before identification is not a candidate
                if stat.S_ISDIR(info.st_mode):
                    total += 1
                    yield entry.name, _version(info)

        with os.scandir(root) as entries:
            # Count all candidates, but retain and inspect only the first page of IDs.
            selected = nsmallest(max(1, limit), candidates(entries), key=lambda item: item[0])[:limit]
        episodes = [_episode_preview(root, name, version) for name, version in selected]
        if not os.path.samestat(os.fstat(root), os.fstat(_root_fd(fds, recording_root))):
            raise ValueError("recording directory changed while listing")
        return dict(episodes=episodes, total=total, truncated=total > limit)


def _references(event, cameras, stamp):
    scalar = event.get("obs_stamp_ms")
    if "obs_stamp_ms" in event and (type(scalar) is not int or not 0 < scalar <= stamp // _MS):
        raise ValueError("invalid scalar observation stamp")
    if "obs_stamps_ns" not in event:
        return scalar
    refs = event["obs_stamps_ns"]
    if isinstance(refs, dict) and refs.keys() == {"image", "state"} and len(cameras) == 1:
        refs = {"images": {next(iter(cameras)): refs["image"]}, "state": refs["state"]}
    if (not isinstance(refs, dict) or refs.keys() != {"images", "state"} or
            not isinstance(refs["images"], dict) or refs["images"].keys() != cameras.keys() or
            any(type(v) is not int or not 0 < v <= stamp for v in (refs["state"], *refs["images"].values()))):
        raise ValueError("observation references must identify every declared input")
    return {"state": refs["state"], **{f"image:{k}": v for k, v in refs["images"].items()}}


def _journal(stage, manifest):
    cameras = manifest["cameras"]
    frames = {key: {} for key in cameras}
    observations = {"state": [], **{f"image:{k}": [] for k in cameras}}
    actions, previous = [], None
    counts = dict(image=0, state=0, action=0)
    members = 3  # manifest, events, SHA256SUMS
    with (stage / "events.jsonl").open("rb") as events:
        for i, line in enumerate(iter(lambda: events.readline(_MAX_LINE + 1), b""), 1):
            if i > _MAX_EVENTS or len(line) > _MAX_LINE:
                raise ValueError("event count or line size exceeds the metadata budget")
            event = json.loads(line.decode("utf-8"))
            if not isinstance(event, dict) or event.get("kind") not in ("image", "state", "action"):
                raise ValueError("invalid journal event")
            kind, stamp, recv = event["kind"], event.get("stamp_ns"), event.get("received_ns")
            if type(stamp) is not int or type(recv) is not int or not 0 < stamp <= recv:
                raise ValueError("invalid sample source and receipt times")
            counts[kind] += 1
            if kind == "image":
                path = event.get("path")
                match = _IMAGE.fullmatch(path) if isinstance(path, str) else None
                if not match or len(match[2]) > 100 or match[1] != event.get("camera") or match[1] not in frames:
                    raise ValueError("expected an exact numeric image path for a declared camera")
                key, filename = match.groups()
                members += 1
                if filename in frames[key] or members > _MAX_MEMBERS:
                    raise ValueError("duplicate frame or too many archive members")
                frames[key][filename] = {k: event[k] for k in ("width", "height") if k in event}
                kind = f"image:{key}"
            else:
                values = event.get("values")
                if (not isinstance(values, list) or len(values) != len(manifest[kind + "_names"]) or
                        any(type(v) not in (int, float) or not -_F32_MAX <= v <= _F32_MAX for v in values)):
                    raise ValueError("invalid or oversized journal vector")
            if kind == "action":
                source, seq = event.get("source"), event.get("seq")
                if (not isinstance(source, str) or not source.strip() or type(seq) is not int or seq < 0 or
                        (previous is not None and previous != (source, seq - 1)) or
                        (actions and (stamp <= actions[-1][0] or recv < actions[-1][1]))):
                    raise ValueError("invalid action source, sequence, or ordering")
                previous = source, seq
                actions.append((stamp, recv, _references(event, cameras, stamp)))
            else:
                rows = observations[kind]
                if rows and (stamp < rows[-1][0] or recv < rows[-1][1]):
                    raise ValueError("out-of-order observations")
                rows.append((stamp, recv))
    if not actions or ("counts" in manifest and manifest["counts"] != counts):
        raise ValueError("no actions or journal counts disagree")
    max_age = manifest.get("max_age_ms", 500) * _MS
    last_action = actions[-1][0]
    for kind, rows in observations.items():
        if not any(last_action < stamp and recv - last_action <= max_age for stamp, recv in rows):
            raise ValueError("missing a fresh observation after the last action")
        stamps = [stamp for stamp, _ in rows]
        receipts = [recv for _, recv in rows]
        for stamp, _, refs in actions:
            if isinstance(refs, dict):
                exact = refs[kind]
                lo = bisect_left(stamps, exact)
                hi = bisect_right(stamps, exact)
                if hi - lo != 1 or rows[lo][1] > stamp:
                    raise ValueError("missing or ambiguous exact causal observation")
            else:
                lo, hi = stamp - max_age, stamp
                if refs is not None:
                    lo, hi = max(lo, refs * _MS), min(hi, (refs + 1) * _MS - 1)
                # Receipts are nondecreasing, so only their causal prefix qualifies.
                start = bisect_left(stamps, lo)
                end = min(bisect_right(stamps, hi), bisect_right(receipts, stamp))
                if end <= start or (refs is not None and end - start != 1):
                    raise ValueError("missing or ambiguous causal observation")
    return frames, observations


def _decode(path, camera, dimensions, budget):
    from PIL import Image

    fmt = "PNG" if path.suffix == ".png" else "JPEG"
    if fmt != _FORMATS[camera["format"]]:
        raise ValueError("image extension disagrees with camera declaration")
    with Image.open(path, formats=(fmt,)) as frame:
        w, h = size = frame.size
        if w * h > min(16 << 20, budget):
            raise ValueError("decoded frame or episode exceeds the pixel budget")
        if any(type(v) is not int or v != {"width": w, "height": h}[key] for key, v in dimensions.items()):
            raise ValueError("journal image dimensions disagree with pixels")
        frame.verify()
    with Image.open(path, formats=(fmt,)) as frame:
        frame.load()
    return size


def _pack(stage, files, archive):
    with (stage / "SHA256SUMS").open("xb") as sums:
        for name in sorted(files):
            sums.write(f"{files[name][1]}  {name}\n".encode("ascii"))
        sums_size = sums.tell()
    with tarfile.open(fileobj=archive, mode="w", format=tarfile.USTAR_FORMAT) as tar:
        for name in [*sorted(files), "SHA256SUMS"]:
            # Fresh TarInfo: regular, fixed mode, uid/gid/mtime all zero, no host names or PAX data.
            member = tarfile.TarInfo(name)
            member.size = sums_size if name == "SHA256SUMS" else files[name][0]
            with (stage / name).open("rb") as src:
                tar.addfile(member, src)
    size = archive.tell()
    if size > _MAX_ARCHIVE:
        raise ValueError("padded tar exceeds the archive byte budget")
    archive.seek(0)
    digest = hashlib.sha256()
    for chunk in iter(lambda: archive.read(_CHUNK), b""):
        digest.update(chunk)
    archive.seek(0)
    return size, digest.hexdigest()


@contextmanager
def episode_archive(recording_root: Path, episode_id: str) -> Iterator[tuple[BinaryIO, int, str]]:
    """Yield (rewound USTAR, byte length, SHA-256) from a checked private snapshot."""
    if not isinstance(episode_id, str) or not _ID.fullmatch(episode_id):
        raise ValueError("invalid episode_id")
    recording_root = Path(recording_root).absolute()
    with ExitStack() as stream, ExitStack() as fds:
        root = _root_fd(fds, recording_root)
        checks = []
        episode = _directory(fds, root, episode_id, checks)
        _entries(episode, ("manifest.json", "events.jsonl", "images"), allow_export=True)
        # Never stage inside a recording source, even if it is writable.
        configured_tmp = os.environ.get("TMPDIR")
        scratch = Path(configured_tmp).absolute() if configured_tmp else _SYSTEM_TMP.resolve(strict=True)
        scratch_fd = _root_fd(fds, scratch, staging=True)
        if (recording_root == scratch or recording_root in scratch.parents or
                os.path.samestat(os.fstat(root), os.fstat(scratch_fd))):
            raise ValueError("upload scratch must be outside the recording root")
        archive = stream.enter_context(tempfile.TemporaryFile(dir=scratch))
        with tempfile.TemporaryDirectory(prefix=".vla-upload-", dir=scratch) as private:
            stage = Path(private)
            files = {}
            total = pixels = 0

            def copy(parent, name, relative, limit=_MAX_FILE):
                nonlocal total
                files[relative] = _copy(parent, name, stage / relative, min(limit, _MAX_ARCHIVE - total), checks)
                total += files[relative][0]

            copy(episode, "manifest.json", "manifest.json", _MAX_MANIFEST)
            copy(episode, "events.jsonl", "events.jsonl")
            manifest = _metadata(stage, episode_id)
            frames, observations = _journal(stage, manifest)
            images = _directory(fds, episode, "images", checks)
            _entries(images, frames)
            stats = {}
            for key, names in frames.items():
                cam = _directory(fds, images, key, checks)
                _entries(cam, names)
                (stage / "images" / key).mkdir(parents=True, mode=0o700)
                size = None
                for name, dimensions in names.items():
                    relative = f"images/{key}/{name}"
                    copy(cam, name, relative)
                    decoded = _decode(stage / relative, manifest["cameras"][key], dimensions, 16_000_000_000 - pixels)
                    if size is not None and decoded != size:
                        raise ValueError("camera resolution changed during capture")
                    size = decoded
                    pixels += size[0] * size[1]
                rows = observations[f"image:{key}"]
                stats[key] = dict(count=len(rows), width=size[0], height=size[1],
                                  first_stamp_ns=rows[0][0], first_received_ns=rows[0][1],
                                  last_stamp_ns=rows[-1][0], last_received_ns=rows[-1][1])
            if "camera_stats" in manifest and manifest["camera_stats"] != stats:
                raise ValueError("camera statistics disagree with snapshot")
            size, digest = _pack(stage, files, archive)
        for parent, name, version in reversed(checks):
            _check_version(os.stat(name, dir_fd=parent, follow_symlinks=False), version)
        # Re-walk the configured root without links, not merely its pinned descriptor.
        if not os.path.samestat(os.fstat(root), os.fstat(_root_fd(fds, recording_root))):
            raise ValueError("recording root changed while preparing the archive")
        fds.close()  # Only the anonymous tar needs to survive the caller's upload.
        yield archive, size, digest
