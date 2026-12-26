"""Bounded optional RGB evidence; failures never hold the scan admission path."""
from collections import OrderedDict, deque
from copy import deepcopy
from contextlib import contextmanager
import threading

import numpy as np

from .camera_geometry import CameraModel, camera_parameter, camera_transform, nearest_depth, project_depth
from .pointcloud_slam_transforms import rigid
from .pointcloud_slam_capture_mount import CaptureMounts, validate_mount_declaration

_JPEG_HISTORY_BYTES = 16 * 1024 * 1024
_JPEG_HISTORY_FRAMES = 180
# Cap speculative background JPEG decoding (~4 Hz once the rolling buffer is
# primed) so high-rate 30 Hz color streams do not saturate the Jetson GIL;
# every compressed frame is still retained in _jpeg_history for exact on-demand
# decoding via take_retained().
_BACKGROUND_DECODE_INTERVAL_NS = 250_000_000
_DEPTH_RECTIFY_MAP_CACHE_MAX = 8
_DEPTH_RECTIFY_MAPS = OrderedDict()
_DEPTH_RECTIFY_LOCK = threading.Lock()
_PIXEL_GRID_CACHE = {}


def _pixel_axes(height, width):
    axes = _PIXEL_GRID_CACHE.get((height, width))
    if axes is None:
        axes = (np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32)[:, None])
        if len(_PIXEL_GRID_CACHE) < 8:
            _PIXEL_GRID_CACHE[(height, width)] = axes
    return axes


def _depth_rectify_maps(source_model, width, height):
    """Return cached cv2 rectification maps for pinhole-distorted depth, or None."""
    try:
        import cv2
    except ImportError:
        return None
    if (getattr(cv2, '__motus_fake__', False) or
            not hasattr(cv2, 'initUndistortRectifyMap') or not hasattr(cv2, 'remap')):
        return None
    key = (width, height, source_model.K.tobytes(), source_model.D.tobytes(),
           source_model.rectified_K.tobytes())
    with _DEPTH_RECTIFY_LOCK:
        cached = _DEPTH_RECTIFY_MAPS.get(key)
        if cached is not None:
            _DEPTH_RECTIFY_MAPS.move_to_end(key)
            return cv2, cached
    k = source_model.K.copy()
    skew = k[0, 1]
    k[0, 1] = 0.
    map_x, map_y = cv2.initUndistortRectifyMap(
        k, source_model.D if source_model.D.size else None, np.eye(3),
        source_model.rectified_K, (width, height), cv2.CV_32FC1,
    )
    if skew:
        map_x = map_x + skew * (map_y - k[1, 2]) / k[1, 1]
    maps = (map_x, map_y)
    with _DEPTH_RECTIFY_LOCK:
        _DEPTH_RECTIFY_MAPS[key] = maps
        while len(_DEPTH_RECTIFY_MAPS) > _DEPTH_RECTIFY_MAP_CACHE_MAX:
            _DEPTH_RECTIFY_MAPS.popitem(last=False)
    return cv2, maps


def _project_rays_depth(depth_f32, rays, valid, camera_from_cloud, K, width, height):
    """Project valid precomputed camera rays directly in float32 without a full 3D copy."""
    if not np.any(valid):
        return np.zeros((height, width), dtype=np.float32)
    d = depth_f32[valid]
    x = rays[:, :, 0][valid] * d
    y = rays[:, :, 1][valid] * d
    transform_64 = rigid(camera_from_cloud)[:3]
    K_64 = np.asarray(K, dtype=np.float64).reshape(3, 3)
    transform = transform_64.astype(np.float32)
    projection = (K_64 @ transform_64).astype(np.float32)
    if np.allclose(transform_64[2, :3], [0., 0., 1.], atol=1e-6, rtol=0.):
        z = d + transform[2, 3] if transform[2, 3] != 0. else d
    else:
        z = transform[2, 0] * x + transform[2, 1] * y + transform[2, 2] * d + transform[2, 3]
    scale = z if np.array_equal(projection[2], transform[2]) else (
        projection[2, 0] * x + projection[2, 1] * y + projection[2, 2] * d + projection[2, 3])
    with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
        u = np.rint((projection[0, 0] * x + projection[0, 1] * y + projection[0, 2] * d + projection[0, 3]) / scale)
        v = np.rint((projection[1, 0] * x + projection[1, 1] * y + projection[1, 2] * d + projection[1, 3]) / scale)
    return nearest_depth(u, v, z, width, height)


def validate_rgb_camera(declaration, *, topic):
    try:
        if (not isinstance(declaration, dict) or declaration.get('schema') not in (None, 'motus.camera/1') or
                not isinstance(topic, str) or not topic or
                declaration.get('format') != 'image/jpeg'):
            raise ValueError('RGB requires a connected JPEG topic')
        CameraModel(declaration)
        return dict(topic=topic, camera_info=deepcopy(declaration))
    except (TypeError, AttributeError, OverflowError) as error:
        raise ValueError('invalid optional RGB declaration') from error


def project_measured_depth(measured, camera_from_cloud, K, width, height):
    depth, source_model, minimum, maximum = measured
    depth_f32 = np.asarray(depth, dtype=np.float32)
    min_f32, max_f32 = np.float32(minimum), np.float32(maximum)
    valid = (np.isfinite(depth_f32) & (depth_f32 > np.float32(0.)) &
             (depth_f32 >= min_f32) & (depth_f32 <= max_f32))
    if isinstance(source_model, CameraModel):
        if source_model.distorted or source_model.K[0, 1] != 0.:
            if depth_f32.shape != (source_model.height, source_model.width):
                raise ValueError('depth dimensions differ from camera geometry')
            # Fast rectification for aligned pinhole-distorted RGB-D pairs
            # (e.g. RealSense aligned_depth_to_color carrying color plumb_bob D):
            # avoids 307k-point backproject+scatter (~445 ms on Jetson -> ~2 ms).
            if (not source_model.fisheye and depth_f32.shape == (height, width) and
                    np.allclose(source_model.rectified_K, K, atol=1e-3, rtol=0.) and
                    np.allclose(camera_from_cloud, np.eye(4), atol=1e-3, rtol=0.)):
                remap = _depth_rectify_maps(source_model, width, height)
                if remap is not None:
                    cv2_mod, (map_x, map_y) = remap
                    clean = np.where(valid, depth_f32, np.float32(0.))
                    return cv2_mod.remap(
                        clean, map_x, map_y,
                        interpolation=cv2_mod.INTER_NEAREST,
                        borderMode=cv2_mod.BORDER_CONSTANT,
                        borderValue=0.,
                    )
            rays = source_model._rays(1)
            valid = valid & np.isfinite(rays[:, :, 0]) & np.isfinite(rays[:, :, 1])
            return _project_rays_depth(depth_f32, rays, valid, camera_from_cloud, K, width, height)
        fx, fy = float(source_model.K[0, 0]), float(source_model.K[1, 1])
        cx, cy = float(source_model.K[0, 2]), float(source_model.K[1, 2])
    else:
        fx, fy, cx, cy = source_model
    source_K = np.array([[fx, 0., cx], [0., fy, cy], [0., 0., 1.]])
    if (depth_f32.shape == (height, width) and np.allclose(source_K, K, atol=1e-3, rtol=0.) and
            np.allclose(camera_from_cloud, np.eye(4), atol=1e-3, rtol=0.)):
        return np.where(valid, depth_f32, np.float32(0.))
    if not np.any(valid):
        return np.zeros((height, width), dtype=np.float32)
    # Compose K @ R @ inv(source_K) once and broadcast 1D pixel axes in float32
    # so non-identity warps avoid int64 np.nonzero and intermediate x/y arrays.
    rigid_T = rigid(camera_from_cloud)
    K_64 = np.asarray(K, dtype=np.float64).reshape(3, 3)
    inv_src = np.array([[1. / fx, 0., -cx / fx],
                        [0., 1. / fy, -cy / fy],
                        [0., 0., 1.]], dtype=np.float64)
    R_src = rigid_T[:3, :3] @ inv_src
    M = (K_64 @ R_src).astype(np.float32)
    r2 = R_src[2].astype(np.float32)
    t = rigid_T[:3, 3].astype(np.float32)
    t_proj = (K_64 @ rigid_T[:3, 3]).astype(np.float32)
    xs_1d, ys_1d = _pixel_axes(*depth_f32.shape)
    d = depth_f32[valid]
    rx_u = (M[0, 0] * xs_1d + M[0, 1] * ys_1d + M[0, 2])[valid]
    ry_v = (M[1, 0] * xs_1d + M[1, 1] * ys_1d + M[1, 2])[valid]
    if (np.allclose(rigid_T[2, :3], [0., 0., 1.], atol=1e-6, rtol=0.) and
            np.allclose(K_64[2], [0., 0., 1.], atol=1e-6, rtol=0.)):
        z = d + t[2] if t[2] != 0. else d
        scale = z
    else:
        rz = (r2[0] * xs_1d + r2[1] * ys_1d + r2[2])[valid]
        z = rz * d + t[2]
        scale = z if (np.array_equal(M[2], r2) and t_proj[2] == t[2]) else (
            (M[2, 0] * xs_1d + M[2, 1] * ys_1d + M[2, 2])[valid] * d + t_proj[2])
    with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
        u = np.rint((rx_u * d + t_proj[0]) / scale)
        v = np.rint((ry_v * d + t_proj[1]) / scale)
    return nearest_depth(u, v, z, width, height)


class RgbLoopInput:
    def __init__(self, descriptor, settings, *, max_pending=10, on_decoded=None):
        self._on_decoded = on_decoded
        self.camera, self.mounts = None, None
        self.K, self.width, self.height, self.frame_id = None, None, None, None
        self._condition = threading.Condition()
        self._frames = deque(maxlen=max(1, max_pending))
        self._jpeg_history = OrderedDict()
        self._jpeg_history_bytes = 0
        self._raw, self._thread, self._closed = None, None, False
        self._generation, self._last_stamp, self._used_stamp = 0, 0, 0
        self._last_decoded_stamp = None
        self._counts = dict(received=0, decoded=0, decode_failures=0, dropped=0, matched=0)
        self._decoding_stamp = None
        self._state = 'disconnected' if descriptor is None else 'fallback'
        self._reason = 'RGB is disconnected' if descriptor is None else 'waiting for fresh RGB'
        try:
            if descriptor is None:
                return
            validated = validate_rgb_camera(descriptor['camera_info'], topic=descriptor['topic'])
            camera = validated['camera_info']; vendor = camera.get('vendor') or {}
            if settings.get('extrinsic_mode') == 'dynamic' and vendor.get('body_mount') is not None:
                mount = validate_mount_declaration(vendor['body_mount'], vendor.get('frame_id', ''))
                self.mounts = CaptureMounts(mount, vendor.get('frame_id', ''), vendor.get('clock_id'))
            self.camera = camera
            self.geometry = CameraModel(camera)
            static_mount = camera_parameter(camera, 'body_from_camera')
            self.static_body_from_color = (None if static_mount is None else
                                           camera_transform(static_mount, 'body_from_camera'))
            baseline = camera_parameter(camera, 'color_from_depth')
            self.depth_from_color = None if baseline is None else np.linalg.inv(camera_transform(baseline))
            self.K, self.width, self.height = self.geometry.rectified_K, self.geometry.width, self.geometry.height
            self.frame_id, self._clock_id = vendor.get('frame_id', ''), vendor.get('clock_id')
        except Exception as error:
            self.camera, self.mounts = None, None
            self._reason = str(error)

    def _fallback(self, reason, *, clear=False):
        self._state, self._reason = 'fallback', str(reason)
        if clear:
            self._generation += 1
            self._raw = None
            self._clear_frames()

    def _clear_frames(self):
        self._frames.clear()
        self._jpeg_history.clear()
        self._jpeg_history_bytes = 0

    def start(self):
        with self._condition:
            if self.camera is not None and not self._closed and self._thread is None:
                try:
                    self._thread = threading.Thread(target=self._run, daemon=True, name='slam-optional-rgb')
                    self._thread.start()
                except Exception as error:
                    self._thread = None
                    self._fallback(error)

    def close(self):
        with self._condition:
            self._closed = True
            self._generation += 1
            self._raw = None
            self._clear_frames()
            self._condition.notify_all()
        if self._thread is not None:
            self._thread.join(timeout=.05)

    def image(self, msg, context=None, *, now_ns):
        with self._condition:
            if self.camera is None or self._closed:
                return
            self._counts['received'] += 1
            try:
                header_stamp = getattr(getattr(msg, 'header', None), 'stamp', None)
                sec, nano = getattr(header_stamp, 'sec', None), getattr(header_stamp, 'nanosec', None)
                if (context is not None and getattr(context, 'time_basis', None) == 'receipt_estimated'
                        and type(getattr(context, 'observation_stamp_ns', None)) is int):
                    stamp = context.observation_stamp_ns
                elif sec is nano is None:
                    stamp = now_ns
                elif type(sec) is int and type(nano) is int and 0 <= nano < 10**9:
                    stamp = sec*10**9 + nano
                else:
                    raise ValueError('RGB timestamp must be integer nanoseconds')
                if (not isinstance(msg.format, str) or 'jpeg' not in msg.format.lower() or
                        not 0 < len(msg.data) <= 4*1024*1024):
                    raise ValueError('RGB requires JPEG data of at most 4 MiB')
                self._last_stamp = stamp
                data = bytes(msg.data)
                # Keep compressed captures for delayed clouds without growing
                # the decoded queue or decoding old frames on the ingress path.
                self._jpeg_history_bytes += len(data) - len(self._jpeg_history.pop(stamp, b''))
                self._jpeg_history[stamp] = data
                while (len(self._jpeg_history) > _JPEG_HISTORY_FRAMES or
                       self._jpeg_history_bytes > _JPEG_HISTORY_BYTES):
                    _, evicted = self._jpeg_history.popitem(last=False)
                    self._jpeg_history_bytes -= len(evicted)
                throttled = (
                    len(self._frames) >= 2
                    and self._last_decoded_stamp is not None
                    and 0 <= stamp - self._last_decoded_stamp < _BACKGROUND_DECODE_INTERVAL_NS
                )
                if not throttled:
                    if self._raw is not None:
                        self._counts['dropped'] += 1
                    self._raw = (stamp, data, self._generation)
                    self._condition.notify()
            except Exception as error:
                self._fallback(error, clear=True)

    def _decode_jpeg(self, data):
        # Read SOF dimensions before OpenCV can allocate an oversized bitmap.
        offset = 2
        dimensions_valid = False
        if data[:2] != b'\xff\xd8':
            raise ValueError('RGB payload is not JPEG')
        while offset+4 <= len(data):
            if data[offset] != 255:
                break
            while offset < len(data) and data[offset] == 255:
                offset += 1
            if offset+3 > len(data):
                break
            marker = data[offset]; offset += 1
            length = int.from_bytes(data[offset:offset+2], 'big')
            if length < 2 or offset+length > len(data):
                break
            if marker in (192, 193, 194, 195, 197, 198, 199, 201, 202, 203, 205, 206, 207):
                if length < 8 or (int.from_bytes(data[offset+3:offset+5], 'big'),
                        int.from_bytes(data[offset+5:offset+7], 'big')) != (self.height, self.width):
                    raise ValueError('JPEG dimensions differ from calibration')
                dimensions_valid = True
                break
            if marker in (218, 217):
                break
            offset += length
        if not dimensions_valid:
            raise ValueError('JPEG dimensions unavailable')
        import cv2
        return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)

    def _rectified_image(self, data):
        image = self._decode_jpeg(data)
        if (not isinstance(image, np.ndarray) or image.shape != (self.height, self.width, 3) or
                image.dtype != np.uint8):
            raise ValueError('RGB decode failed or dimensions differ from calibration')
        return self.geometry.rectify_color(image)

    def _run(self):
        while True:
            with self._condition:
                self._condition.wait_for(lambda: self._closed or self._raw is not None)
                if self._closed:
                    return
                stamp, data, generation = self._raw
                self._raw = None
                self._decoding_stamp = stamp
            try:
                image = self._rectified_image(data)
                with self._condition:
                    if self._closed or generation != self._generation:
                        continue
                    self._frames.append((stamp, image))
                    self._last_decoded_stamp = stamp
                    self._counts['decoded'] += 1
                    self._state, self._reason = 'ready', None
                    self._condition.notify_all()
                # Never call the owner while holding the decoder condition:
                # gateway capture/publication takes its lock before ours.
                if self._on_decoded is not None:
                    self._on_decoded(stamp)
            except Exception as error:
                with self._condition:
                    if generation == self._generation and not self._closed:
                        self._counts['decode_failures'] += 1
                        # Clear old decoded images, preserving newer queued input for recovery.
                        self._generation += 1
                        if self._raw is not None:
                            stamp, data, _ = self._raw
                            self._raw = (stamp, data, self._generation)
                        self._clear_frames()
                        self._fallback(error)
            finally:
                with self._condition:
                    self._decoding_stamp = None
                    self._condition.notify_all()

    def take(self, cloud_stamp, now_ns, *, exact=False, wait_s=0., max_skew_ns=None):
        with self._condition:
            if wait_s > 0:
                # Only wait for an already received matching JPEG. This is a
                # scheduling budget, never an input timestamp/skew constraint.
                skew = 0 if exact or max_skew_ns is None else max_skew_ns
                self._condition.wait_for(lambda: self._closed or
                    any(abs(item[0] - cloud_stamp) <= skew for item in self._frames) or
                    ((self._decoding_stamp is None or abs(self._decoding_stamp - cloud_stamp) > skew) and
                     (self._raw is None or abs(self._raw[0] - cloud_stamp) > skew)), timeout=wait_s)
            if self.camera is None or self._closed:
                return None
            candidates = list(self._frames)
            if exact:
                candidates = [item for item in candidates if item[0] == cloud_stamp]
                if not candidates:
                    return None
            if not candidates:
                if not self._jpeg_history:
                    self._fallback('no decoded RGB available')
                return None
            selected = min(candidates, key=lambda item: abs(item[0]-cloud_stamp))
            if max_skew_ns is not None and abs(selected[0]-cloud_stamp)>max_skew_ns:
                return None
            self._used_stamp = selected[0]
            selected_index = min(range(len(self._frames)), key=lambda i: abs(self._frames[i][0]-cloud_stamp))
            del self._frames[selected_index]
            self._jpeg_history_bytes -= len(self._jpeg_history.pop(selected[0], b''))
            self._counts['matched'] += 1
            self._state, self._reason = 'ready', None
            return selected[0], selected[1], self._generation

    def take_retained(self, cloud_stamp, *, max_skew_ns):
        with self._condition:
            if self._closed:
                return None
            stamp = min(self._jpeg_history, key=lambda value: abs(value-cloud_stamp), default=None)
            if stamp is None or abs(stamp-cloud_stamp) > max_skew_ns:
                return None
            data = self._jpeg_history.pop(stamp)
            self._jpeg_history_bytes -= len(data)
            generation = self._generation
        image = self._rectified_image(data)
        with self._condition:
            if self._closed or generation != self._generation:
                return None
            self._used_stamp = stamp
            self._counts['matched'] += 1
            self._state, self._reason = 'ready', None
            return stamp, image, generation

    @contextmanager
    def publication(self, generation):
        """Serialize the final publication check with RGB invalidation."""
        with self._condition:
            yield not self._closed and generation == self._generation

    def mount(self, packet, now_ns):
        with self._condition:
            if self.mounts is not None:
                try:
                    self.mounts.observe(packet, now_ns)
                except Exception as error:
                    self._fallback(error, clear=True)

    def capture_mount(self, stamp_ns, fallback_static_matrix, now_ns):
        with self._condition:
            try:
                if self.camera is None:
                    return None
                if self.mounts is None:
                    if self.static_body_from_color is not None:
                        return self.static_body_from_color.copy()
                    cloud_mount = rigid(fallback_static_matrix)
                    return cloud_mount if self.depth_from_color is None else cloud_mount @ self.depth_from_color
                matrix = self.mounts.matrix_at(stamp_ns)
                if matrix is None:
                    raise ValueError('no numeric mount covers the RGB capture')
                return matrix
            except Exception as error:
                self._fallback(error)
                return None

    def info(self):
        with self._condition:
            return dict(self._counts, state=self._state, reason=self._reason,
                        buffered_frames=len(self._frames), pending_raw=int(self._raw is not None))
