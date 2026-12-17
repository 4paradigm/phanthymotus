"""Inspect local M1 attempts and Recorder ZIPs and build checked upload snapshots."""
from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
import hashlib
from heapq import nsmallest
from inspect import signature
import json
import os
from pathlib import Path
import re
import stat
from struct import Struct, error as StructError
import tarfile
import tempfile
from typing import BinaryIO
import zipfile
import zlib

# Wire limits, also enforced independently by the receiving worker.
_MAX_ARCHIVE = 1 << 30
_MAX_FILE = 32 << 20
_MAX_MANIFEST = 1 << 20
_MAX_MEMBERS = 32_768
_MAX_EVENTS = 131_072
_MAX_LINE = 64 << 10
_CHUNK = 1 << 20
_RAW_FORMAT = "m1_raw"
_ZIP_FORMAT = "recorder_zip"
_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}")
_ZIP_NAME = re.compile(rf"record-({_ID.pattern})\.zip")
_ZIP_MEMBERS = {"manifest.json", "metadata.yaml", "bag_0.mcap"}
_ZIP_DIRECTORY_MAX = 128 << 10
_ZIP_HEADER = Struct("<4s5H3I2H")
_ZIP_EXTRA = Struct("<HH")
_MCAP_MAGIC = b"\x89MCAP0\r\n"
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


def _copy_bytes(src, dst, remaining):
    digest = hashlib.sha256()
    while remaining:
        data = src.read(min(remaining, _CHUNK))
        if not data:
            raise ValueError("raw file truncated while copying")
        dst.write(data)
        digest.update(data)
        remaining -= len(data)
    return digest.hexdigest()


def _copy(parent, name, target, limit, checks):
    before = os.stat(name, dir_fd=parent, follow_symlinks=False)
    if not stat.S_ISREG(before.st_mode) or before.st_nlink != 1:
        raise ValueError("expected a regular raw file with exactly one link")
    if not 0 < before.st_size <= limit:
        raise ValueError("raw file or episode exceeds the byte budget, or is empty")
    version = _version(before)
    # O_NONBLOCK also covers a FIFO substituted between stat and open.
    with os.fdopen(os.open(name, _FILE, dir_fd=parent), "rb") as src:
        _check_version(os.fstat(src.fileno()), version)
        with target.open("xb") as dst:
            digest = _copy_bytes(src, dst, before.st_size)
            os.fchmod(dst.fileno(), 0o400)
        _check_version(os.fstat(src.fileno()), version)
    checks.append((parent, name, version))
    return before.st_size, digest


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


def _preview_manifest(raw):
    return json.loads(raw.decode("utf-8"), object_pairs_hook=_manifest_object, parse_constant=_invalid_constant)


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
    return _preview_manifest(raw)


def _preview_row(episode_id, source_format, status="incomplete_or_invalid"):
    return dict(episode_id=episode_id, format=source_format, ready_for_upload=False, outcome=None, raw_status=None,
                task=None, robot_type=None, cameras=[], fps=None, counts={}, status=status)


def _episode_preview(root, episode_id, version):
    row = _preview_row(episode_id, _RAW_FORMAT)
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


class _ZipIndexReader:
    """Bound zipfile's central-directory and footer reads before it allocates."""

    def __init__(self, source, size):
        self.source = source
        self.size = size

    def tell(self):
        return self.source.tell()

    def seek(self, offset, whence=os.SEEK_SET):
        if whence == os.SEEK_END:
            offset += self.size
        elif whence == os.SEEK_CUR:
            offset += self.tell()
        if not 0 <= offset <= self.size:
            raise ValueError("invalid ZIP offset")
        return self.source.seek(offset)

    def read(self, size=-1):
        remaining = self.size - self.tell()
        size = remaining if size < 0 else size
        if size > _ZIP_DIRECTORY_MAX:
            raise ValueError("ZIP directory exceeds the read budget")
        return self.source.read(min(size, remaining))


def _zip64_extra(extra):
    # The seekable Recorder writer only adds ZIP64 size information, never link/alias extras.
    if not extra:
        return b""
    if len(extra) < _ZIP_EXTRA.size or _ZIP_EXTRA.unpack_from(extra) != (1, len(extra) - _ZIP_EXTRA.size):
        raise ValueError("unsupported ZIP extra field")
    return extra[_ZIP_EXTRA.size:]


def _zip_member_offsets(source, size):
    if not 0 < size <= _MAX_ARCHIVE:
        raise ValueError("ZIP exceeds the wire byte budget")
    with zipfile.ZipFile(_ZipIndexReader(source, size)) as package:
        entries = package.infolist()
        directory_offset = package.start_dir
    if len(entries) != len(_ZIP_MEMBERS) or {info.orig_filename for info in entries} != _ZIP_MEMBERS:
        raise ValueError("expected exactly the three Recorder ZIP members")
    if sum(info.file_size for info in entries) > _MAX_ARCHIVE:
        raise ValueError("ZIP exceeds the expanded byte budget")

    offsets = {}
    end = 0
    for info in sorted(entries, key=lambda member: member.header_offset):
        cap = _MAX_ARCHIVE if info.filename == "bag_0.mcap" else _MAX_MANIFEST
        if (info.filename != info.orig_filename or info.header_offset != end or info.volume != 0
                or stat.S_IFMT(info.external_attr >> 16) not in (0, stat.S_IFREG) or info.external_attr & 0x18
                or info.flag_bits & ~0x806  # UTF-8 and DEFLATE level hints only; no encryption or data descriptors.
                or not 0 < info.file_size <= cap or not 0 < info.compress_size <= min(cap, size)
                or info.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED)
                or (info.compress_type == zipfile.ZIP_STORED and info.compress_size != info.file_size)):
            raise ValueError("invalid Recorder ZIP member")
        _zip64_extra(info.extra)
        source.seek(end)
        header = source.read(_ZIP_HEADER.size)
        if len(header) != _ZIP_HEADER.size:
            raise ValueError("incomplete ZIP local header")
        magic, _, flags, compression, _, _, crc, compressed, expanded, n_name, n_extra = _ZIP_HEADER.unpack(header)
        name = info.filename.encode("ascii")
        start = end + _ZIP_HEADER.size + n_name + n_extra
        end = start + info.compress_size
        if (magic != b"PK\x03\x04" or (flags, compression, crc) != (info.flag_bits, info.compress_type, info.CRC)
                or end > directory_offset or n_name != len(name) or source.read(n_name) != name):
            raise ValueError("ZIP member disagrees with its local header")
        extra = _zip64_extra(source.read(n_extra))
        sizes = [expanded, compressed]
        for i, value in enumerate(sizes):
            if value == 0xffffffff:
                if len(extra) < 8:
                    raise ValueError("missing local ZIP64 size")
                sizes[i], extra = int.from_bytes(extra[:8], "little"), extra[8:]
        if extra or sizes != [info.file_size, info.compress_size]:
            raise ValueError("inconsistent ZIP member sizes")
        offsets[info.filename] = info, start
    if end != directory_offset:
        raise ValueError("unexpected bytes before ZIP directory")
    return offsets


def _zip_chunks(source, info, offset):
    # ZipExtFile stops at the declared uncompressed size. Check actual DEFLATE EOF and size as well.
    decoder = zlib.decompressobj(-zlib.MAX_WBITS) if info.compress_type == zipfile.ZIP_DEFLATED else None
    source.seek(offset)
    remaining = info.compress_size
    expanded = crc = 0
    while remaining:
        block = source.read(min(remaining, _CHUNK))
        if not block:
            raise ValueError("truncated ZIP member")
        remaining -= len(block)
        while True:
            if decoder is None:
                chunk, block = block, b""
            else:
                chunk = decoder.decompress(block, _CHUNK)
                block = decoder.unconsumed_tail
                if decoder.unused_data or (decoder.eof and (remaining or block)):
                    raise ValueError("unexpected bytes after DEFLATE stream")
            expanded += len(chunk)
            if expanded > info.file_size:
                raise ValueError("ZIP member exceeds its declared size")
            crc = zlib.crc32(chunk, crc)
            if chunk:
                yield chunk
            if not block and (decoder is None or len(chunk) < _CHUNK or decoder.eof):
                break
    if (decoder is not None and not decoder.eof) or expanded != info.file_size or crc != info.CRC:
        raise ValueError("ZIP member integrity check failed")


def _zip_manifest_summary(manifest, episode_id):
    if (not isinstance(manifest, dict) or manifest.get("episode_id") != episode_id
            or type(manifest.get("schema_version")) is not int or manifest["schema_version"] not in (1, 2)
            or manifest.get("state") != "saved" or manifest.get("error") != ""
            or manifest.get("degraded") is not False or type(manifest.get("queue_dropped")) is not int
            or manifest["queue_dropped"] != 0
            or manifest.get("serialization_format") != "cdr" or not isinstance(manifest.get("streams"), list)):
        raise ValueError("invalid saved Recorder manifest")

    v2 = manifest["schema_version"] == 2
    topics, cameras = set(), set()
    images = joints = actions = 0
    named_frames = False
    for stream in manifest["streams"]:
        if not isinstance(stream, dict):
            raise ValueError("invalid Recorder stream")
        topic, fmt, written = stream.get("topic"), stream.get("format"), stream.get("written")
        ros_type, drops = stream.get("ros_type"), stream.get("queue_dropped", 0)
        if (not isinstance(topic, str) or not topic.startswith("/") or topic in topics
                or (not isinstance(fmt, str) and not (v2 and fmt is None))
                or type(written) is not int or not 0 <= written <= _MAX_ARCHIVE):
            raise ValueError("invalid Recorder stream counters or identity")
        if stream.get("identity_error") or stream.get("discovery_warning") or type(drops) is not int or drops != 0:
            raise ValueError("invalid Recorder stream diagnostics")
        topics.add(topic)
        if v2:
            if ros_type is None and written == 0:
                continue
            if not isinstance(ros_type, str) or not ros_type:
                raise ValueError("invalid Recorder stream ROS type")
        if ros_type == "sensor_msgs/msg/CompressedImage" or (not v2 and fmt in _FORMATS):
            images += written
            key = stream.get("cam_key")
            if (stream.get("id_source") in ("camera_info", "camera_map")
                    and isinstance(key, str) and _CAMERA.fullmatch(key)):
                if key in cameras:
                    raise ValueError("duplicate Recorder camera key")
                cameras.add(key)
                named_frames |= written > 0
        elif fmt is not None and fmt.startswith("control/"):
            actions += written
        elif fmt in ("sensor/skeleton", "state/joint") or (v2 and fmt is None and ros_type == "std_msgs/msg/String"):
            empty = stream.get("joint_messages_empty", 0)
            if type(empty) is not int or not 0 <= empty <= written:
                raise ValueError("invalid Recorder empty joint count")
            tail = [part for part in topic.split("/") if part][-2:]
            if fmt is None and any(part in ("control", "action") for part in tail):
                actions += written - empty
            else:
                joints += written - empty

    row = _preview_row(episode_id, _ZIP_FORMAT, "no_valid_samples")
    fps = manifest.get("fps")
    row.update(outcome="saved", raw_status="valid", task=_preview_text(manifest.get("task"), 200),
               robot_type=_preview_text(manifest.get("robot_type"), 64),
               fps=fps if type(fps) is int and 0 < fps <= _MAX_EVENTS else None,
               cameras=sorted(cameras), counts=dict(image=images, state=joints, action=actions))
    if named_frames and joints:
        row.pop("status")
        row["ready_for_upload"] = True
    return row


def _read_recorder_zip(source, size, episode_id, *, upload=False):
    try:
        members = _zip_member_offsets(source, size)
        raw = b"".join(_zip_chunks(source, *members["manifest.json"]))
        row = _zip_manifest_summary(_preview_manifest(raw), episode_id)
        if upload:
            if not row["ready_for_upload"]:
                raise ValueError("Recorder ZIP has no valid samples")
            for _ in _zip_chunks(source, *members["metadata.yaml"]):
                pass
            bag = members["bag_0.mcap"]
            prefix = tail = b""
            for chunk in _zip_chunks(source, *bag):
                if len(prefix) < len(_MCAP_MAGIC):
                    prefix = (prefix + chunk[:len(_MCAP_MAGIC)])[:len(_MCAP_MAGIC)]
                tail = (tail + chunk[-len(_MCAP_MAGIC):])[-len(_MCAP_MAGIC):]
            if bag[0].file_size < 2 * len(_MCAP_MAGIC) or prefix != _MCAP_MAGIC or tail != _MCAP_MAGIC:
                raise ValueError("invalid MCAP boundaries")
        return row
    except (zipfile.BadZipFile, NotImplementedError, RuntimeError, EOFError, StructError, zlib.error):
        raise ValueError("invalid Recorder ZIP") from None


def _source(root, episode_id, source_format):
    name = episode_id if source_format == _RAW_FORMAT else f"record-{episode_id}.zip"
    try:
        info = os.stat(name, dir_fd=root, follow_symlinks=False)
    except FileNotFoundError:
        return None
    if (stat.S_ISDIR(info.st_mode) if source_format == _RAW_FORMAT
            else stat.S_ISREG(info.st_mode) and info.st_nlink == 1):
        return name, _version(info)
    return None


def _zip_preview(root, episode_id, name, version):
    try:
        with os.fdopen(os.open(name, _FILE, dir_fd=root), "rb", buffering=0) as source:
            _check_version(os.fstat(source.fileno()), version)
            row = _read_recorder_zip(source, version[4], episode_id)
            _check_version(os.fstat(source.fileno()), version)
        _check_version(os.stat(name, dir_fd=root, follow_symlinks=False), version)
        return row
    except (OSError, ValueError, RecursionError):
        return _preview_row(episode_id, _ZIP_FORMAT)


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
        root_version = _version(os.fstat(root))

        def candidates(entries):
            nonlocal total
            for entry in entries:
                valid_raw = _ID.fullmatch(entry.name)
                zip_name = _ZIP_NAME.fullmatch(entry.name)
                if not (valid_raw or zip_name):
                    continue
                try:
                    info = entry.stat(follow_symlinks=False)
                    if valid_raw and stat.S_ISDIR(info.st_mode):
                        episode_id, source_format = entry.name, _RAW_FORMAT
                    elif zip_name and stat.S_ISREG(info.st_mode) and info.st_nlink == 1:
                        episode_id, source_format = zip_name[1], _ZIP_FORMAT
                        if _source(root, episode_id, _RAW_FORMAT) is not None:
                            continue  # The raw name represents this ID, including duplicates, in the count.
                    else:
                        continue
                except OSError:
                    continue  # a child that disappears before identification is not a candidate
                total += 1
                yield episode_id, source_format, entry.name, _version(info)

        with os.scandir(root) as entries:
            # Count all candidates, but retain and inspect only the first page of IDs.
            selected = nsmallest(max(1, limit), candidates(entries), key=lambda item: item[0])[:limit]
        _check_version(os.fstat(root), root_version)
        episodes = []
        for episode_id, source_format, name, version in selected:
            other = _ZIP_FORMAT if source_format == _RAW_FORMAT else _RAW_FORMAT
            try:
                if _source(root, episode_id, other) is not None:
                    row = _preview_row(episode_id, None, "ambiguous_duplicate")
                else:
                    row = (_episode_preview(root, episode_id, version) if source_format == _RAW_FORMAT else
                           _zip_preview(root, episode_id, name, version))
                    if _source(root, episode_id, other) is not None:
                        row = _preview_row(episode_id, None, "ambiguous_duplicate")
            except OSError:
                row = _preview_row(episode_id, source_format)
            episodes.append(row)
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
    options = {}
    if "formats" in signature(Image.open).parameters:
        options["formats"] = (fmt,)
    else:
        # Older Pillow cannot restrict identification to a single decoder.
        magic = b"\x89PNG\r\n\x1a\n" if fmt == "PNG" else b"\xff\xd8\xff"
        with path.open("rb") as raw:
            if raw.read(len(magic)) != magic:
                raise ValueError("decoded image format disagrees with camera declaration")
    with Image.open(path, **options) as frame:
        if frame.format != fmt:
            raise ValueError("decoded image format disagrees with camera declaration")
        w, h = size = frame.size
        if w * h > min(16 << 20, budget):
            raise ValueError("decoded frame or episode exceeds the pixel budget")
        if any(type(v) is not int or v != {"width": w, "height": h}[key] for key, v in dimensions.items()):
            raise ValueError("journal image dimensions disagree with pixels")
        frame.verify()
    with Image.open(path, **options) as frame:
        if frame.format != fmt:
            raise ValueError("decoded image format disagrees with camera declaration")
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


def _snapshot_zip(root, name, version, archive, episode_id):
    size = version[4]
    if not 0 < size <= _MAX_ARCHIVE:
        raise ValueError("ZIP exceeds the wire byte budget")
    with os.fdopen(os.open(name, _FILE, dir_fd=root), "rb") as source:
        _check_version(os.fstat(source.fileno()), version)
        digest = _copy_bytes(source, archive, size)
        _check_version(os.fstat(source.fileno()), version)
    archive.seek(0)
    _read_recorder_zip(archive, size, episode_id, upload=True)
    archive.seek(0)
    return size, digest


def _confirm_upload_source(fds, recording_root, root, episode_id, other_format):
    # Re-walk without links and check the competing name just before releasing the snapshot.
    before = os.fstat(root)
    if not os.path.samestat(before, os.fstat(_root_fd(fds, recording_root))):
        raise ValueError("recording root changed while preparing the archive")
    if _source(root, episode_id, other_format) is not None:
        raise ValueError("ambiguous duplicate episode")
    _check_version(os.fstat(root), _version(before))


@contextmanager
def episode_archive(recording_root: Path, episode_id: str) -> Iterator[tuple[BinaryIO, int, str, str]]:
    """Yield (rewound snapshot, byte length, SHA-256, Content-Type)."""
    if not isinstance(episode_id, str) or not _ID.fullmatch(episode_id):
        raise ValueError("invalid episode_id")
    recording_root = Path(recording_root).absolute()
    with ExitStack() as stream, ExitStack() as fds:
        root = _root_fd(fds, recording_root)
        raw = _source(root, episode_id, _RAW_FORMAT)
        zipped = _source(root, episode_id, _ZIP_FORMAT)
        if raw is not None and zipped is not None:
            raise ValueError("ambiguous duplicate episode")
        if raw is None and zipped is None:
            raise ValueError("no eligible local episode")
        checks = []
        if raw is not None:
            episode = _directory(fds, root, episode_id, checks)
            _check_version(os.fstat(episode), raw[1])
            _entries(episode, ("manifest.json", "events.jsonl", "images"), allow_export=True)
        # Never stage inside a recording source, even if it is writable.
        configured_tmp = os.environ.get("TMPDIR")
        scratch = Path(configured_tmp).absolute() if configured_tmp else _SYSTEM_TMP.resolve(strict=True)
        scratch_fd = _root_fd(fds, scratch, staging=True)
        if (recording_root == scratch or recording_root in scratch.parents or
                os.path.samestat(os.fstat(root), os.fstat(scratch_fd))):
            raise ValueError("upload scratch must be outside the recording root")
        archive = stream.enter_context(tempfile.TemporaryFile(dir=scratch))
        if zipped is not None:
            name, version = zipped
            size, digest = _snapshot_zip(root, name, version, archive, episode_id)
            _confirm_upload_source(fds, recording_root, root, episode_id, _RAW_FORMAT)
            _check_version(os.stat(name, dir_fd=root, follow_symlinks=False), version)
            fds.close()
            yield archive, size, digest, "application/zip"
            return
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
        _confirm_upload_source(fds, recording_root, root, episode_id, _ZIP_FORMAT)
        fds.close()  # Only the anonymous snapshot needs to survive the caller's upload.
        yield archive, size, digest, "application/x-tar"
