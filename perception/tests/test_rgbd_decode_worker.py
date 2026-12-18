"""Unit tests for the dedicated GIL-free RGB-D decode child process."""
import zlib
import numpy as np
import pytest

from plugins.rgbd_decode_worker import RgbdDecodeWorker, decode_frame_payload


def _make_sample(width=32, height=24):
    cv2 = pytest.importorskip('cv2')
    if not hasattr(cv2, 'IMWRITE_PNG_COMPRESSION') or not hasattr(cv2, 'imencode') or not hasattr(cv2, 'imdecode'):
        pytest.skip('real cv2 imencode/imdecode unavailable')
    rng = np.random.default_rng(7)
    img = rng.integers(20, 235, size=(height, width, 3), dtype=np.uint8)
    ok, jpg = cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, 95])
    assert ok
    depth = np.full((height, width), 1500, dtype='<u2')
    zdepth = zlib.compress(depth.tobytes(), 1)
    return jpg.tobytes(), zdepth, depth


def test_decode_frame_payload_returns_quality_png_and_optional_depth():
    jpg_bytes, zdepth, depth = _make_sample(32, 24)
    cfg = {'color_size': [32, 24], 'depth_size': [32, 24], 'floating': False}
    quality, png_bytes, rect_bytes, depth_out, dtype_str = decode_frame_payload(
        jpg_bytes, zdepth, cfg, need_depth=True)
    assert quality['visual_usable'] is True
    assert quality['depth_fraction'] == pytest.approx(1.0)
    assert png_bytes[:8] == b'\x89PNG\r\n\x1a\n'
    assert rect_bytes == b''
    assert dtype_str == 'uint16'
    assert np.array_equal(np.frombuffer(depth_out, dtype='<u2').reshape(24, 32), depth)

    _, _, _, depth_empty, _ = decode_frame_payload(jpg_bytes, zdepth, cfg, need_depth=False)
    assert depth_empty == b''


def test_rgbd_decode_worker_process_roundtrip_and_error_handling():
    jpg_bytes, zdepth, depth = _make_sample(32, 24)
    worker = RgbdDecodeWorker(color_size=(32, 24), depth_size=(32, 24), floating=False)
    try:
        quality, png_bytes, rect_jpg, depth_arr = worker.process_frame(
            jpg_bytes, zdepth, need_depth=False)
        assert quality['visual_usable'] is True
        assert png_bytes[:8] == b'\x89PNG\r\n\x1a\n'
        assert rect_jpg is None
        assert depth_arr is None

        quality2, png_bytes2, _, depth_arr2 = worker.process_frame(
            jpg_bytes, zdepth, need_depth=True)
        assert quality2['visual_usable'] is True
        assert png_bytes2 == png_bytes
        assert depth_arr2 is not None and np.array_equal(depth_arr2, depth)

        # Invalid payload raises ValueError without crashing the worker process.
        with pytest.raises(ValueError):
            worker.process_frame(jpg_bytes, b'not-valid-zlib', need_depth=False)

        # Worker stays alive and serves subsequent valid frames.
        quality3, _, _, _ = worker.process_frame(jpg_bytes, zdepth, need_depth=False)
        assert quality3['visual_usable'] is True
    finally:
        worker.close()
    assert worker.process.poll() is not None
