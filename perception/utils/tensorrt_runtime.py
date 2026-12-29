"""
utils/tensorrt_runtime.py — Shared TensorRT / CUDA runtime for Jetson plugins.

Jetson + CUDA + TensorRT are platform capabilities of the perception base
image. Vision plugins (OCR, obstacle, ...) only ship their own engines and
pre/post-processing; everything below is the common part:

    JetPack family selection   → tensorrt_family()
    TensorRT ↔ numpy dtypes    → trt_dtype_to_numpy()
    engine bytes (+ metadata)  → read_engine_file()
    CUDA stream / buffers      → CudaRuntime
    deserialize / execute      → TensorRTEngine

Works with TensorRT 8.5 (JetPack 5.1.1) and TensorRT 10 (JetPack 6.x / 7.x,
DRIVE OS 7): both expose the tensor-name based API (num_io_tensors,
set_tensor_address, execute_async_v3) that this module relies on. `tensorrt`
itself is imported lazily so importing this module on a non-Jetson host is
harmless.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import json
import logging
import math
import os
import queue
import re
import threading
import weakref
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)

__all__ = [
    "TensorRTError",
    "TensorRTShapeError",
    "tensorrt_family",
    "tensorrt_version",
    "normalize_family",
    "trt_dtype_to_numpy",
    "read_engine_file",
    "load_cuda_runtime",
    "shared_trt_logger",
    "trt_init_lock",
    "CudaRuntime",
    "TensorRTEngine",
]


class TensorRTError(RuntimeError):
    """Raised for TensorRT / CUDA runtime failures."""


class TensorRTShapeError(TensorRTError, ValueError):
    """Raised when an input shape is not covered by any engine profile."""


# ── JetPack family selection ─────────────────────────────────────────────────

# TensorRT major → engine bundle family. Engines are not portable across
# TensorRT majors, so the family is decided by the TensorRT that is actually
# importable at runtime, never by a Docker build argument.
_TRT_FAMILIES = {8: "jp511", 10: "jp61"}
_FAMILY_ALIASES = {
    "511": "jp511", "jp511": "jp511", "jp5": "jp511",
    "61": "jp61", "jp61": "jp61", "jp6": "jp61",
    "71": "jp71", "jp71": "jp71", "jp7.1": "jp71", "jetson-jp7.1": "jp71",
    "dos70": "dos70", "driveos7": "dos70", "driveos-7": "dos70",
}

# NVIDIA DRIVE OS 7 (Thor; the AgiBot A3's ADU) also runs TensorRT 10 — 10.13 —
# so the major alone would hand it Orin plans built for TensorRT 10.4, which do
# not load on a different GPU. Its kernel is the tell, the same way
# agent-core/src/hostarch.py tells it apart: an NVIDIA BSP kernel (`-tegra`)
# on the 6.1 line, which no JetPack release uses. A host property read at
# runtime — like the TensorRT version — not an image ENV or build argument.
_DRIVEOS_FAMILY = "dos70"
_DRIVEOS_KERNEL_RE = re.compile(r"\b6\.1\.\d+\S*-tegra\b")

# NVIDIA JetPack 7.x (L4T R38.x/R39.x, Jetson Thor, Ubuntu 24.04) also runs
# TensorRT 10, so the major alone would hand it Orin (jp61 / TRT 10.4) plans,
# which do not load on Thor (sm_110). The 6.8.x-tegra kernel says "JetPack 7";
# which bundle then follows from the TensorRT *in this image*, not from the
# host: the jp71 image carries its own CUDA 13.0 + TensorRT 10.13 (the nvidia
# runtime injects only libcuda), a plan only loads on the TensorRT that built
# it, and a newer driver runs older CUDA. So a jp7.1 image is just as valid on
# a JetPack 7.2 host (R39, driver 595, measured on `thor`) — which is exactly
# what resource-center serves one (lib/arch.ts keepBestMinorLine) — and keying
# on the host driver would refuse an image that works. A TensorRT with no
# bundle (a future jp7.2 image's 10.16) is refused by name instead.
_JP7_FAMILIES = {"10.13": "jp71"}
_JP7_KERNEL_RE = re.compile(r"\b6\.8\.\d+\S*-tegra\b")


def _kernel_string() -> str:
    try:
        with open("/proc/version") as f:
            return f.read()
    except OSError:
        return ""


def on_driveos() -> bool:
    """True on an NVIDIA DRIVE OS 7 host (see _DRIVEOS_KERNEL_RE)."""
    return bool(_DRIVEOS_KERNEL_RE.search(_kernel_string()))


def on_jp7() -> bool:
    """True on an NVIDIA JetPack 7 host (6.8.x-tegra kernel, L4T R38.x/R39.x)."""
    return bool(_JP7_KERNEL_RE.search(_kernel_string()))


def tensorrt_version() -> str:
    """Return the importable TensorRT version string (raises TensorRTError)."""
    try:
        import tensorrt
    except ImportError as error:
        raise TensorRTError("TensorRT is not available in this runtime") from error
    return str(getattr(tensorrt, "__version__", ""))


def _jp7_family(version_text: str) -> str:
    """The JetPack 7 bundle family for this image's TensorRT, or raise."""
    minor = ".".join(version_text.split(".")[:2])
    family = _JP7_FAMILIES.get(minor)
    if family is None:
        known = ", ".join(f"TensorRT {v} → {f}" for v, f in _JP7_FAMILIES.items())
        raise TensorRTError(
            f"no JetPack 7 engine bundle for TensorRT {version_text} ({known}); "
            f"build one with perception/tools/build_engine.py in this image"
        )
    return family


def tensorrt_family(version: str | None = None) -> str:
    """Map the runtime TensorRT version to an engine family ("jp511"/"jp61"/"jp71"/"dos70").

    Passing an explicit `version` skips importing tensorrt (used by tests and
    by manifests that want to describe both families).

    A major newer than any family we ship engines for is treated as the newest
    family and warned about, rather than refused: refusing would take a device
    down on a JetPack upgrade, and the engines may well still load. But plans are
    not guaranteed portable across TensorRT majors, so the warning is the only
    thing standing between a silent mismatch and a confusing runtime failure —
    when it appears, build engines for that major.

    JetPack 7 (6.8.x-tegra) is the exception: its image ships its own TensorRT,
    so the family is looked up by that TensorRT's minor (`_JP7_FAMILIES`) and
    one with no bundle is refused by name.
    """
    text = tensorrt_version() if version is None else str(version)
    try:
        major = int(text.split(".", 1)[0])
    except ValueError as error:
        raise TensorRTError(f"Unsupported TensorRT version: {text or 'unknown'}") from error
    newest_major = max(_TRT_FAMILIES)
    if major > newest_major:
        if on_driveos():
            newest = _DRIVEOS_FAMILY
        elif on_jp7():
            return _jp7_family(text)
        else:
            newest = _TRT_FAMILIES[newest_major]
        log.warning(
            "[tensorrt] TensorRT %s is newer than any engine family we ship; "
            "using '%s' engines, which were built for TensorRT %d. Plans are not "
            "portable across majors — build a '%s' bundle for TensorRT %d.",
            text, newest, newest_major, newest, major,
        )
        return newest
    family = _TRT_FAMILIES.get(major)
    if family is None:
        raise TensorRTError(f"Unsupported TensorRT version: {text}")
    if major == 10:
        if on_driveos():
            return _DRIVEOS_FAMILY
        if on_jp7():
            return _jp7_family(text)
    return family


def normalize_family(value: object) -> str | None:
    """Normalize a user/env supplied family hint ("61", "jp511", ...) or None."""
    if value is None:
        return None
    return _FAMILY_ALIASES.get(str(value).strip().lower())


# ── dtype mapping ────────────────────────────────────────────────────────────

def trt_dtype_to_numpy(trt_module, dtype) -> np.dtype:
    """Map TensorRT dtypes to numpy without going through trt.nptype().

    TensorRT 8.x's nptype() still references np.bool, which NumPy 1.24 removed,
    so on the jp511 stack (TRT 8.5 + numpy 1.24.4) it raises AttributeError the
    moment an engine is loaded. Resolve the common dtypes ourselves and only
    fall back to nptype() for anything exotic.
    """
    mapping = {
        trt_module.DataType.FLOAT: np.float32,
        trt_module.DataType.HALF: np.float16,
        trt_module.DataType.INT8: np.int8,
        trt_module.DataType.INT32: np.int32,
        trt_module.DataType.BOOL: np.bool_,
    }
    for name in ("UINT8", "INT64"):
        member = getattr(trt_module.DataType, name, None)
        if member is not None:
            mapping[member] = getattr(np, name.lower())
    try:
        return np.dtype(mapping[dtype])
    except KeyError:
        return np.dtype(trt_module.nptype(dtype))


# ── engine file ──────────────────────────────────────────────────────────────

# ── TensorRT's own logging ───────────────────────────────────────────────────

# Messages TensorRT emits per *inference* and which say nothing an operator can
# act on. The profile one is the loud case: an engine with several optimization
# profiles — OCR's recognizer, whose input width varies — logs two to twelve
# lines every time the input shape crosses a profile boundary, which on a
# camera stream is several times a second:
#
#   [TRT] [W] ICudaEngine::getProfileDimensions: bindingIndex 0 is not in
#             profile 1. Using bindingIndex = 2 instead.
#
# It is TensorRT translating a binding index through its own deprecated API and
# then correcting itself. Nothing is wrong and nothing is dropped.
#
# Filtering has to happen *here* rather than through Python's logging config,
# because these lines never go through Python logging at all: they are printed
# by the C++ logger object we hand to the runtime. Raising the severity to
# ERROR would also work and would also throw away the warnings that matter —
# a deserialize failing on a version mismatch is a W.
_TRT_SUPPRESSED = (
    "is not in profile",
)

# TensorRT 10.x registers one global logger behind an internal C++ mutex, and
# its pybind11 bindings (`Runtime`, `deserialize_cuda_engine`) hold the Python
# GIL while acquiring that mutex. If a Python `ILogger.log()` callback calls
# `logging` directly (which releases the GIL during `write()`), concurrent
# engine loads across vision plugins trigger an AB-BA deadlock (thread A holds
# TRT's mutex waiting for the GIL; thread B holds the GIL waiting for TRT's
# mutex). Enqueuing messages onto a C-backed SimpleQueue (qsize/put_nowait
# never acquire a Python lock, never release the GIL, never perform I/O) and
# draining on a dedicated thread avoids the deadlock; sharing one logger per
# `tensorrt` module also satisfies TensorRT 10's single-logger invariant.
#
# Verified on Jetson Thor (JetPack 7.1, TensorRT 10.13.3): 5-thread concurrent
# load + inference across vop, depth, pose, ocr, and sensevoice-gpu completed
# in 2,298 ms with zero deadlocks (reproducing the hang reliably without this
# lock + async logger).
_TRT_INIT_LOCK = threading.Lock()
# WeakKeyDictionary avoids leaking per-test fake `tensorrt` modules; the real
# `sys.modules["tensorrt"]` module is never collected and each engine also keeps
# a strong reference to `self._logger`.
_TRT_LOGGERS_BY_MODULE: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()
# Soft cap + best-effort drop counter (kept lock-free so ILogger.log() never
# blocks or releases the GIL; minor overshoot/under-count only affects the
# warning count).
_TRT_LOG_MAX_QUEUED = 4096
_TRT_LOG_QUEUE: queue.SimpleQueue[tuple[int, str]] = queue.SimpleQueue()
_TRT_LOG_DROPPED = 0
_TRT_LOG_DRAIN_PID: int | None = None


def _reset_trt_state_after_fork() -> None:
    """Reinitialize module-global TensorRT lock/queue state in a fork()ed child.

    If another thread held `_TRT_INIT_LOCK` during `fork()` (e.g. ASR forking
    its VAD worker while a vision plugin deserializes an engine), the child
    would inherit a permanently locked mutex and dead drain thread.
    """
    global _TRT_INIT_LOCK, _TRT_LOG_QUEUE, _TRT_LOG_DROPPED, _TRT_LOG_DRAIN_PID
    _TRT_INIT_LOCK = threading.Lock()
    _TRT_LOG_QUEUE = queue.SimpleQueue()
    _TRT_LOG_DROPPED = 0
    _TRT_LOG_DRAIN_PID = None


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_trt_state_after_fork)


def _ensure_trt_log_drain() -> None:
    global _TRT_LOG_DRAIN_PID
    pid = os.getpid()
    if _TRT_LOG_DRAIN_PID == pid:
        return

    def _drain() -> None:
        global _TRT_LOG_DROPPED
        while True:
            level, text = _TRT_LOG_QUEUE.get()
            dropped = _TRT_LOG_DROPPED
            if dropped:
                _TRT_LOG_DROPPED -= dropped
                try:
                    log.warning(
                        "[TRT] dropped ~%d log message(s) (queue full at %d)",
                        dropped,
                        _TRT_LOG_MAX_QUEUED,
                    )
                except Exception:  # noqa: BLE001
                    pass
            try:
                log.log(level, "[TRT] %s", text)
            except Exception:  # noqa: BLE001
                pass

    threading.Thread(target=_drain, name="trt-log-drain", daemon=True).start()
    _TRT_LOG_DRAIN_PID = pid


def _make_logger(trt):
    """A TensorRT logger that drops known per-inference noise and routes the rest
    through a non-blocking queue into this module's logger, so it carries a
    timestamp like everything else without ever releasing the GIL inside TRT."""
    severities = {}
    try:
        base = trt.ILogger
    except AttributeError:          # very old bindings: no interface to subclass
        return trt.Logger(trt.Logger.WARNING)

    class _FilteredLogger(base):
        def __init__(self):
            base.__init__(self)

        def log(self, severity, msg):
            global _TRT_LOG_DROPPED
            text = str(msg)
            if any(noise in text for noise in _TRT_SUPPRESSED):
                return
            if _TRT_LOG_QUEUE.qsize() >= _TRT_LOG_MAX_QUEUED:
                _TRT_LOG_DROPPED += 1
                return
            level = severities.get(severity, logging.INFO)
            _TRT_LOG_QUEUE.put_nowait((level, text))

    severities.update({
        trt.Logger.INTERNAL_ERROR: logging.ERROR,
        trt.Logger.ERROR: logging.ERROR,
        trt.Logger.WARNING: logging.WARNING,
        trt.Logger.INFO: logging.DEBUG,      # TensorRT's INFO is our DEBUG
        trt.Logger.VERBOSE: logging.DEBUG,
    })
    return _FilteredLogger()


def trt_init_lock() -> threading.Lock:
    """Return the live process-wide lock serializing TensorRT runtime/engine init.

    Always fetch through this accessor rather than caching `_TRT_INIT_LOCK` at
    import time, so callers see the fresh lock installed after `fork()`.
    Never call `shared_trt_logger()` while holding this lock (non-reentrant).
    """
    return _TRT_INIT_LOCK


def shared_trt_logger(trt):
    """Return one process-wide TensorRT logger for `trt` (thread-safe).

    Shared across all TensorRT call sites (`TensorRTEngine`, `KokoroTRT`,
    `TensorRTCudaSession`) to uphold TensorRT 10's single-logger invariant.
    """
    with trt_init_lock():
        # Always verify the drain thread belongs to the current PID even when
        # returning a cached logger (a fork()ed child inherits the cache dict
        # without the parent's background drain thread).
        _ensure_trt_log_drain()
        try:
            cached = _TRT_LOGGERS_BY_MODULE.get(trt)
        except TypeError:
            cached = None
        if cached is not None:
            return cached
        logger = _make_logger(trt)
        try:
            _TRT_LOGGERS_BY_MODULE[trt] = logger
        except TypeError:
            pass
        return logger


def read_engine_file(path: str | Path) -> tuple[dict, bytes]:
    """Read a serialized engine, stripping an optional JSON metadata header.

    Ultralytics-style exports prefix the engine with `<int32 size><json>`.
    Plain TensorRT engines are returned unchanged with `{}` metadata.
    """
    try:
        serialized = Path(path).read_bytes()
    except OSError as error:
        raise TensorRTError(f"TensorRT engine could not be read: {path}") from error
    if len(serialized) < 8:
        return {}, serialized
    metadata_size = int.from_bytes(serialized[:4], "little", signed=True)
    if metadata_size <= 0 or metadata_size > min(len(serialized) - 4, 1 << 20):
        return {}, serialized
    try:
        metadata = json.loads(serialized[4 : 4 + metadata_size].decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return {}, serialized
    if not isinstance(metadata, dict) or "task" not in metadata:
        return {}, serialized
    return metadata, serialized[4 + metadata_size :]


# ── CUDA runtime ─────────────────────────────────────────────────────────────

_CUDART_CANDIDATES = (
    "libcudart.so",
    "libcudart.so.13",
    "libcudart.so.12",
    "libcudart.so.11.0",
)


def load_cuda_runtime():
    """Load libcudart via direct dlopen() before falling back to find_library().

    On Linux `ctypes.util.find_library()` forks `/sbin/ldconfig -p` over a pipe,
    which races with concurrent multiprocessing forks (e.g. ASR's VAD worker)
    and can hang engine startup forever waiting for EOF on an inherited fd.
    """
    last_error: OSError | None = None
    for candidate in _CUDART_CANDIDATES:
        try:
            return ctypes.CDLL(candidate)
        except OSError as error:
            last_error = error
    library = ctypes.util.find_library("cudart")
    if library:
        try:
            return ctypes.CDLL(library)
        except OSError as error:
            last_error = error
    raise TensorRTError("CUDA Runtime library could not be loaded") from last_error


class CudaRuntime:
    """Minimal checked wrapper around the CUDA Runtime C API (one stream)."""

    _MEMCPY_HOST_TO_DEVICE = 1
    _MEMCPY_DEVICE_TO_HOST = 2
    _STREAM_NON_BLOCKING = 1

    def __init__(self, device_id: int = 0):
        self._device_id = int(device_id)
        self._lib = load_cuda_runtime()
        self._bind()
        self._stream = ctypes.c_void_p()
        self._set_device()
        self._check(
            self._lib.cudaStreamCreateWithFlags(
                ctypes.byref(self._stream), self._STREAM_NON_BLOCKING
            ),
            "cudaStreamCreateWithFlags",
        )

    def _bind(self) -> None:
        lib = self._lib
        lib.cudaGetErrorString.argtypes = [ctypes.c_int]
        lib.cudaGetErrorString.restype = ctypes.c_char_p
        lib.cudaSetDevice.argtypes = [ctypes.c_int]
        lib.cudaSetDevice.restype = ctypes.c_int
        lib.cudaStreamCreateWithFlags.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_uint,
        ]
        lib.cudaStreamCreateWithFlags.restype = ctypes.c_int
        lib.cudaStreamDestroy.argtypes = [ctypes.c_void_p]
        lib.cudaStreamDestroy.restype = ctypes.c_int
        lib.cudaStreamSynchronize.argtypes = [ctypes.c_void_p]
        lib.cudaStreamSynchronize.restype = ctypes.c_int
        lib.cudaMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
        lib.cudaMalloc.restype = ctypes.c_int
        lib.cudaFree.argtypes = [ctypes.c_void_p]
        lib.cudaFree.restype = ctypes.c_int
        lib.cudaMemcpyAsync.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_int,
            ctypes.c_void_p,
        ]
        lib.cudaMemcpyAsync.restype = ctypes.c_int

    def _check(self, code: int, operation: str) -> None:
        if code == 0:
            return
        message = self._lib.cudaGetErrorString(code)
        detail = message.decode("utf-8", errors="replace") if message else str(code)
        raise TensorRTError(f"{operation} failed with CUDA error {code}: {detail}")

    def _set_device(self) -> None:
        self._check(self._lib.cudaSetDevice(self._device_id), "cudaSetDevice")

    @property
    def stream_handle(self) -> int:
        return int(self._stream.value or 0)

    def malloc(self, size: int) -> int:
        self._set_device()
        pointer = ctypes.c_void_p()
        self._check(
            self._lib.cudaMalloc(ctypes.byref(pointer), ctypes.c_size_t(int(size))),
            "cudaMalloc",
        )
        if not pointer.value:
            raise TensorRTError("cudaMalloc returned a null device pointer")
        return int(pointer.value)

    def free(self, pointer: int) -> None:
        if not pointer:
            return
        self._set_device()
        self._check(self._lib.cudaFree(ctypes.c_void_p(pointer)), "cudaFree")

    def copy_host_to_device(self, pointer: int, array: np.ndarray) -> None:
        self._set_device()
        self._check(
            self._lib.cudaMemcpyAsync(
                ctypes.c_void_p(pointer),
                ctypes.c_void_p(array.ctypes.data),
                ctypes.c_size_t(array.nbytes),
                self._MEMCPY_HOST_TO_DEVICE,
                self._stream,
            ),
            "cudaMemcpyAsync(H2D)",
        )

    def copy_device_to_host(self, array: np.ndarray, pointer: int) -> None:
        self._set_device()
        self._check(
            self._lib.cudaMemcpyAsync(
                ctypes.c_void_p(array.ctypes.data),
                ctypes.c_void_p(pointer),
                ctypes.c_size_t(array.nbytes),
                self._MEMCPY_DEVICE_TO_HOST,
                self._stream,
            ),
            "cudaMemcpyAsync(D2H)",
        )

    def synchronize(self) -> None:
        self._set_device()
        self._check(self._lib.cudaStreamSynchronize(self._stream), "cudaStreamSynchronize")

    def close(self) -> None:
        stream = getattr(self, "_stream", None)
        if stream is None or not stream.value:
            return
        self._stream = ctypes.c_void_p()
        self._set_device()
        self._check(self._lib.cudaStreamDestroy(stream), "cudaStreamDestroy")


# ── TensorRT engine ──────────────────────────────────────────────────────────

class TensorRTEngine:
    """One deserialized engine + execution context + reusable CUDA buffers.

    Supports one primary input and explicitly opted-in static auxiliary inputs.
    Any number of outputs are supported. Static and
    dynamic-shape engines are handled the same way: `infer()` selects the
    optimization profile covering the input shape, sets it, resolves output
    shapes, grows device buffers on demand and runs H2D → execute → D2H →
    sync on the engine's own stream. Calls are serialized with a lock, so an
    instance may be shared between threads.
    """

    def __init__(self, path: str | Path, *, device_id: int = 0,
                 primary_input: str | None = None):
        import tensorrt as trt

        self.path = str(path)
        self._trt = trt
        self._lock = threading.Lock()
        self._cuda: CudaRuntime | None = None
        self._runtime = None
        self._engine = None
        self._context = None
        self._device_buffers: dict[str, int] = {}
        self._device_capacity: dict[str, int] = {}
        self._active_profile = 0
        self._active_shape: tuple[int, ...] | None = None

        self.metadata, serialized = read_engine_file(self.path)
        try:
            self._cuda = CudaRuntime(device_id)
            # Reuse one process-wide logger and serialize runtime creation /
            # deserialization so concurrent plugin starts cannot race on
            # TensorRT 10's internal global logger mutex.
            self._logger = shared_trt_logger(trt)
            with trt_init_lock():
                self._runtime = trt.Runtime(self._logger)
                self._engine = self._runtime.deserialize_cuda_engine(serialized)
                del serialized
                if self._engine is None:
                    # Overwhelmingly this is a version mismatch: an engine plan is
                    # tied to the exact TensorRT that built it, and the reason it
                    # does not match is almost never visible from here — the
                    # detail sits in TensorRT's own log line, which lands in the
                    # container log well above this traceback and is easy to miss.
                    # Say the runtime version so the two numbers can be compared
                    # without going looking.
                    raise TensorRTError(
                        f"failed to deserialize TensorRT engine: {self.path}. "
                        f"This runtime is TensorRT {tensorrt_version()}; an engine "
                        f"plan only loads on the version that built it, so a "
                        f"bundle built elsewhere must be rebuilt against this one "
                        f"(see the preceding [TRT] [E] line for the version it "
                        f"expects)."
                    )
                self._context = self._engine.create_execution_context()
                if self._context is None:
                    raise TensorRTError(f"failed to create TensorRT context: {self.path}")

            names = [
                self._engine.get_tensor_name(index)
                for index in range(self._engine.num_io_tensors)
            ]
            inputs = [
                name for name in names
                if self._engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT
            ]
            if primary_input is None and len(inputs) != 1:
                raise TensorRTError(
                    f"TensorRT engine must have exactly one input; got {inputs} ({self.path})"
                )
            if primary_input is not None and primary_input not in inputs:
                raise TensorRTError(f"unknown primary input {primary_input!r}; got {inputs}")
            self.input_name: str = primary_input or inputs[0]
            self.auxiliary_shapes = {}
            self.auxiliary_dtypes = {}
            for name in inputs:
                if name == self.input_name:
                    continue
                shape = tuple(int(v) for v in self._engine.get_tensor_shape(name))
                if not shape or any(v <= 0 for v in shape):
                    raise TensorRTShapeError(f"auxiliary input {name} must have a static shape; got {shape}")
                self.auxiliary_shapes[name] = shape
                self.auxiliary_dtypes[name] = trt_dtype_to_numpy(trt, self._engine.get_tensor_dtype(name))
            self.output_names: list[str] = [name for name in names if name not in inputs]
            if not self.output_names:
                raise TensorRTError(f"TensorRT engine has no outputs ({self.path})")
            self.input_dtype: np.dtype = trt_dtype_to_numpy(
                trt, self._engine.get_tensor_dtype(self.input_name)
            )
            self.output_dtypes: dict[str, np.dtype] = {
                name: trt_dtype_to_numpy(trt, self._engine.get_tensor_dtype(name))
                for name in self.output_names
            }
            self.profiles: list[tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]] = (
                self._read_profiles()
            )
        except Exception:
            self.close()
            raise

    # ── shape / profile helpers ──────────────────────────────────────────

    def _read_profiles(self):
        static_shape = tuple(int(v) for v in self._engine.get_tensor_shape(self.input_name))
        if static_shape and all(v > 0 for v in static_shape):
            return [(static_shape, static_shape, static_shape)]
        profiles = []
        for index in range(self._engine.num_optimization_profiles):
            minimum, optimum, maximum = self._engine.get_tensor_profile_shape(
                self.input_name, index
            )
            profiles.append(
                tuple(tuple(int(v) for v in shape) for shape in (minimum, optimum, maximum))
            )
        if not profiles:
            raise TensorRTError(f"TensorRT engine has no optimization profile ({self.path})")
        return profiles

    @property
    def is_static(self) -> bool:
        return len(self.profiles) == 1 and self.profiles[0][0] == self.profiles[0][2]

    @property
    def input_shape(self) -> tuple[int, ...] | None:
        """Static input shape, or None for dynamic engines."""
        return self.profiles[0][0] if self.is_static else None

    @property
    def optimization_shape(self) -> tuple[int, ...]:
        """Optimum shape of the first profile (useful for warm-up)."""
        return self.profiles[0][1]

    def select_profile(self, shape: tuple[int, ...]) -> int:
        """Return the profile index best covering `shape` (TensorRTShapeError)."""
        candidates = []
        for index, (minimum, optimum, maximum) in enumerate(self.profiles):
            if len(shape) != len(minimum):
                continue
            if all(lo <= v <= hi for v, lo, hi in zip(shape, minimum, maximum)):
                distance = sum(
                    abs(math.log(max(1, v) / max(1, o))) for v, o in zip(shape, optimum)
                )
                candidates.append((distance, index))
        if candidates:
            return min(candidates)[1]
        ranges = [{"min": lo, "max": hi} for lo, _opt, hi in self.profiles]
        raise TensorRTShapeError(
            f"TensorRT input shape {tuple(shape)} is outside profiles {ranges} ({self.path})"
        )

    # ── execution ────────────────────────────────────────────────────────

    def infer(self, array: np.ndarray, *, auxiliary_inputs=None) -> list[np.ndarray]:
        """Run the primary array and all declared auxiliary tensors."""
        array = np.ascontiguousarray(array, dtype=self.input_dtype)
        shape = tuple(int(v) for v in array.shape)
        auxiliary_inputs = auxiliary_inputs or {}
        if set(auxiliary_inputs) != set(self.auxiliary_shapes):
            raise TensorRTShapeError(
                f"expected auxiliary inputs {sorted(self.auxiliary_shapes)}, got {sorted(auxiliary_inputs)}"
            )
        auxiliary = {}
        for name, value in auxiliary_inputs.items():
            value = np.ascontiguousarray(value, dtype=self.auxiliary_dtypes[name])
            if value.shape != self.auxiliary_shapes[name]:
                raise TensorRTShapeError(
                    f"auxiliary input {name} shape {value.shape} must be {self.auxiliary_shapes[name]}"
                )
            auxiliary[name] = value
        with self._lock:
            if self._context is None or self._cuda is None:
                raise TensorRTError(f"TensorRT engine is closed ({self.path})")
            cuda = self._cuda
            context = self._context
            if shape != self._active_shape:
                profile = self.select_profile(shape)
                if profile != self._active_profile:
                    if not context.set_optimization_profile_async(profile, cuda.stream_handle):
                        raise TensorRTError(f"failed to select TensorRT profile {profile}")
                    self._active_profile = profile
                if not context.set_input_shape(self.input_name, shape):
                    raise TensorRTError(f"TensorRT rejected input shape {shape} ({self.path})")
                for name, value in auxiliary.items():
                    if not context.set_input_shape(name, value.shape):
                        raise TensorRTShapeError(f"TensorRT rejected auxiliary shape {name}: {value.shape}")
                self._active_shape = shape

            outputs: list[np.ndarray] = []
            for name in self.output_names:
                output_shape = tuple(int(v) for v in context.get_tensor_shape(name))
                if any(v < 0 for v in output_shape):
                    raise TensorRTError(
                        f"TensorRT produced unresolved output shape {output_shape} for {name}"
                    )
                outputs.append(np.empty(output_shape, dtype=self.output_dtypes[name]))

            input_pointer = self._ensure_capacity(self.input_name, array.nbytes)
            context.set_tensor_address(self.input_name, input_pointer)
            for name, output in zip(self.output_names, outputs):
                context.set_tensor_address(name, self._ensure_capacity(name, output.nbytes))

            cuda.copy_host_to_device(input_pointer, array)
            for name, value in auxiliary.items():
                pointer = self._ensure_capacity(name, value.nbytes)
                context.set_tensor_address(name, pointer)
                cuda.copy_host_to_device(pointer, value)
            if not context.execute_async_v3(cuda.stream_handle):
                raise TensorRTError(f"TensorRT execute_async_v3 failed ({self.path})")
            for name, output in zip(self.output_names, outputs):
                cuda.copy_device_to_host(output, self._device_buffers[name])
            cuda.synchronize()
            return outputs

    def _ensure_capacity(self, name: str, required: int) -> int:
        required = max(1, int(required))
        pointer = self._device_buffers.get(name, 0)
        if pointer and required <= self._device_capacity.get(name, 0):
            return pointer
        if pointer:
            self._cuda.free(pointer)
            self._device_buffers[name] = 0
            self._device_capacity[name] = 0
        pointer = self._cuda.malloc(required)
        self._device_buffers[name] = pointer
        self._device_capacity[name] = required
        return pointer

    # ── lifecycle ────────────────────────────────────────────────────────

    def close(self) -> None:
        # Taken under the same lock as infer(): a model-affecting config can
        # close a stale adapter while a worker that missed its stop deadline
        # is still inside infer(). Without the lock that frees CUDA buffers
        # and destroys the stream under an in-flight execution — a
        # use-after-free. With it, close() blocks until the in-flight infer()
        # finishes, and any later infer() sees _context is None and raises.
        lock = getattr(self, "_lock", None)
        if lock is None:  # partially constructed instance (__del__ path)
            return
        with lock:
            cuda = getattr(self, "_cuda", None)
            buffers = getattr(self, "_device_buffers", {})
            if cuda is not None:
                for name, pointer in list(buffers.items()):
                    try:
                        cuda.free(pointer)
                    except Exception:
                        log.debug("cudaFree failed for %s", name, exc_info=True)
            self._device_buffers = {}
            self._device_capacity = {}
            self._active_shape = None
            self._context = None
            self._engine = None
            self._runtime = None
            if cuda is not None:
                self._cuda = None
                try:
                    cuda.close()
                except Exception:
                    log.debug("cudaStreamDestroy failed", exc_info=True)

    def __del__(self):
        try:
            self.close()
        except Exception:
            # Interpreter shutdown can unload CUDA before Python finalizers run.
            pass
