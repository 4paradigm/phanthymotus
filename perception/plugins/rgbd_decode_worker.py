"""Dedicated child process for GIL-free RGB-D frame decoding and PNG encoding.

Running cv2.imdecode, zlib depth decompression, observation_quality, and
lossless PNG encoding inside an isolated Python process prevents heavy
co-located plugins (e.g. pointcloud_slam, pointcloud, asr) from starving
rgbd_odometry on the shared perception GIL.
"""
from __future__ import annotations

import json
import os
import struct
import subprocess
import sys
import numpy as np

from .camera_geometry import decode_depth_zlib
from .rgbd_geometry import observation_quality

_REQ_HDR = struct.Struct('<IIB')   # color_len, depth_len, flags (bit 0 = need_depth)
_RESP_HDR = struct.Struct('<IIII')  # meta_len, png_len, rect_len, depth_len


def _read_exact_buffer(stream, size: int) -> bytearray | None:
    if size <= 0:
        return bytearray()
    buf = bytearray(size)
    view = memoryview(buf)
    offset = 0
    while offset < size:
        chunk = stream.read(size - offset)
        if not chunk:
            return None
        n = len(chunk)
        view[offset:offset + n] = chunk
        offset += n
    return buf


def _read_exact(stream, size: int) -> bytes | None:
    buf = _read_exact_buffer(stream, size)
    return None if buf is None else bytes(buf)


def decode_frame_payload(color_bytes: bytes, depth_bytes: bytes, config: dict, *, need_depth: bool = False):
    """Decode JPEG color + zlib depth, compute quality, and encode lossless depth PNG."""
    import cv2

    color_width, color_height = config['color_size']
    depth_width, depth_height = config['depth_size']
    floating = bool(config.get('floating', False))

    image = cv2.imdecode(np.frombuffer(color_bytes, np.uint8), cv2.IMREAD_COLOR)
    raw_depth = decode_depth_zlib(depth_bytes, depth_width, depth_height, floating=floating)
    if image is None or image.shape != (color_height, color_width, 3):
        raise ValueError('RGB-D payload does not match declared image dimensions')
    if (color_width, color_height) != (depth_width, depth_height):
        raise ValueError('RGB-D camera geometry is required for different image sizes')

    depth_image = raw_depth
    image_quality = observation_quality(image, depth_image)

    png_pixels = depth_image
    png_parameters = [cv2.IMWRITE_PNG_COMPRESSION, 0]
    if depth_image.dtype != np.uint16:
        png_pixels = np.ascontiguousarray(depth_image, dtype='<f4').view(np.uint8).reshape(
            color_height, color_width, 4)
    ok, png = cv2.imencode('.png', png_pixels, png_parameters)
    if not ok:
        raise ValueError('RGB-D lossless depth encoding failed')

    png_bytes = png.tobytes()
    depth_out = np.ascontiguousarray(depth_image).tobytes() if need_depth else b''
    depth_dtype = str(depth_image.dtype)
    return image_quality, png_bytes, b'', depth_out, depth_dtype


def _worker_main() -> int:
    stdin = sys.stdin.buffer
    stdout = sys.stdout.buffer
    init_line = stdin.readline()
    if not init_line:
        return 0
    config = json.loads(init_line.decode('utf-8'))
    while True:
        hdr = _read_exact(stdin, _REQ_HDR.size)
        if hdr is None:
            return 0
        color_len, depth_len, flags = _REQ_HDR.unpack(hdr)
        color_bytes = _read_exact(stdin, color_len)
        depth_bytes = _read_exact(stdin, depth_len)
        if color_bytes is None or depth_bytes is None:
            return 0
        need_depth = bool(flags & 1)
        try:
            quality, png_bytes, rect_bytes, depth_bytes_out, depth_dtype = decode_frame_payload(
                color_bytes, depth_bytes, config, need_depth=need_depth)
            meta_bytes = json.dumps({'quality': quality, 'depth_dtype': depth_dtype}).encode('utf-8')
        except Exception as error:
            meta_bytes = json.dumps({'error': str(error)}).encode('utf-8')
            png_bytes = rect_bytes = depth_bytes_out = b''
        stdout.write(_RESP_HDR.pack(len(meta_bytes), len(png_bytes), len(rect_bytes), len(depth_bytes_out)))
        stdout.write(meta_bytes)
        if png_bytes:
            stdout.write(png_bytes)
        if rect_bytes:
            stdout.write(rect_bytes)
        if depth_bytes_out:
            stdout.write(depth_bytes_out)
        stdout.flush()


class RgbdDecodeWorker:
    """Parent-side client for one persistent GIL-free RGB-D decode child process."""

    def __init__(self, *, color_size: tuple[int, int], depth_size: tuple[int, int], floating: bool = False):
        self.color_size = (int(color_size[0]), int(color_size[1]))
        self.depth_size = (int(depth_size[0]), int(depth_size[1]))
        self.floating = bool(floating)
        self._closed = False
        env = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', PYTHONUNBUFFERED='1')
        # Ensure the perception root (parent of plugins/) is importable in the child.
        perception_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        existing_pp = env.get('PYTHONPATH', '')
        parts = [p for p in existing_pp.split(os.pathsep) if p]
        if perception_root not in parts:
            parts.insert(0, perception_root)
        env['PYTHONPATH'] = os.pathsep.join(parts)
        self.process = subprocess.Popen(
            [sys.executable, '-m', 'plugins.rgbd_decode_worker'],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            env=env,
        )
        init_payload = json.dumps({
            'color_size': list(self.color_size),
            'depth_size': list(self.depth_size),
            'floating': self.floating,
        }).encode('utf-8') + b'\n'
        self.process.stdin.write(init_payload)
        self.process.stdin.flush()

    def process_frame(self, color_bytes: bytes, depth_bytes: bytes, *, need_depth: bool = False):
        """Decode one RGB-D pair off the parent GIL.

        Returns (image_quality, png_bytes, rect_jpeg_bytes_or_None, depth_array_or_None).
        """
        if self._closed or self.process.poll() is not None:
            raise BrokenPipeError('RGB-D decode worker is not running')
        flags = 1 if need_depth else 0
        self.process.stdin.write(_REQ_HDR.pack(len(color_bytes), len(depth_bytes), flags))
        self.process.stdin.write(color_bytes)
        self.process.stdin.write(depth_bytes)
        self.process.stdin.flush()

        hdr = _read_exact(self.process.stdout, _RESP_HDR.size)
        if hdr is None:
            raise BrokenPipeError('RGB-D decode worker closed stdout unexpectedly')
        meta_len, png_len, rect_len, depth_len = _RESP_HDR.unpack(hdr)
        meta_bytes = _read_exact(self.process.stdout, meta_len)
        png_bytes = _read_exact(self.process.stdout, png_len)
        rect_bytes = _read_exact(self.process.stdout, rect_len)
        depth_buf = _read_exact_buffer(self.process.stdout, depth_len)
        if meta_bytes is None or png_bytes is None or rect_bytes is None or depth_buf is None:
            raise BrokenPipeError('RGB-D decode worker truncated response')
        meta = json.loads(meta_bytes.decode('utf-8'))
        if 'error' in meta:
            raise ValueError(meta['error'])
        depth_arr = None
        if depth_buf:
            w, h = self.color_size
            depth_arr = np.frombuffer(depth_buf, dtype=np.dtype(meta['depth_dtype'])).reshape(h, w)
        return meta['quality'], png_bytes, (rect_bytes or None), depth_arr

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        proc = self.process
        try:
            if proc.stdin is not None:
                proc.stdin.close()
        except Exception:
            pass
        try:
            proc.wait(timeout=1.0)
        except Exception:
            try:
                proc.terminate()
                proc.wait(timeout=1.0)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
        try:
            if proc.stdout is not None:
                proc.stdout.close()
        except Exception:
            pass


if __name__ == '__main__':
    raise SystemExit(_worker_main())
