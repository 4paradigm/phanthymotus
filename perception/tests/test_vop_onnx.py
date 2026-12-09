"""CPU ONNX backend for vop: backend selection, path resolution, decoding."""

from __future__ import annotations

import json

import numpy as np
import pytest

from vision_stubs import _FakeExecutor  # noqa: F401

import plugins.vop as vop_plugin
import plugins.vision_onnx as onnx_runtime
from plugins.vision_runtime import LetterboxMeta


def _meta(w=640, h=480):
    return LetterboxMeta(1.0, 0.0, 0.0, w, h)


def test_backend_defaults_to_tensorrt_and_follows_the_model(monkeypatch):
    monkeypatch.delenv("VOP_BACKEND", raising=False)
    monkeypatch.delenv("VOP_ONNX_MODEL", raising=False)
    assert vop_plugin.configured_backend({}) == "tensorrt"
    assert vop_plugin.configured_backend({"model": "/models/vop/x.onnx"}) == "onnx"
    assert vop_plugin.configured_backend({"backend": "onnx"}) == "onnx"
    assert vop_plugin.configured_backend({"backend": "tensorrt"}) == "tensorrt"


def test_onnx_model_path_joins_the_model_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("VOP_MODEL_DIR", str(tmp_path))
    model = tmp_path / "chair.onnx"
    model.write_bytes(b"not a real model")
    plugin = vop_plugin.VideoObjectPerceptionPlugin(
        {"backend": "onnx", "model": "chair.onnx"}, "testns", _FakeExecutor()
    )
    assert plugin._onnx_model_path() == str(model)


def test_onnx_backend_reads_the_sidecar_vocabulary(tmp_path, monkeypatch):
    monkeypatch.setenv("VOP_MODEL_DIR", str(tmp_path))
    model = tmp_path / "chair.onnx"
    model.write_bytes(b"not a real model")
    (tmp_path / "vocab.json").write_text(
        json.dumps({"classes": ["chair", "person"]}), encoding="utf-8"
    )
    plugin = vop_plugin.VideoObjectPerceptionPlugin(
        {"backend": "onnx", "model": "chair.onnx"}, "testns", _FakeExecutor()
    )
    path, vocab = plugin._resolve_engine()
    assert path == str(model)
    assert vocab == ["chair", "person"]


def test_nms_free_rows_are_passed_through():
    rows = np.asarray(
        [[[10.0, 20.0, 30.0, 40.0, 0.9, 0.0],
          [50.0, 60.0, 70.0, 80.0, 0.8, 1.0]]],
        dtype=np.float32,
    )
    out = onnx_runtime.detections_from_output([rows], _meta())
    assert out.shape == (2, 6)
    assert np.allclose(out, rows[0])


def test_standard_yolov8_rows_are_decoded_with_nms():
    rows = np.zeros((1, 5, 10), dtype=np.float32)
    rows[0, :, 0] = [320.0, 240.0, 40.0, 40.0, 0.90]
    rows[0, :, 1] = [320.0, 240.0, 40.0, 40.0, 0.80]
    rows[0, :, 2] = [100.0, 100.0, 20.0, 20.0, 0.10]
    out = onnx_runtime.detections_from_output(
        [rows], _meta(), conf_floor=0.5, iou_threshold=0.45
    )
    assert out.shape == (1, 6)
    assert out[0, 4] == pytest.approx(0.90)
    assert out[0, 5] == pytest.approx(0.0)


def test_standard_rows_are_undone_once_by_vision_runtime():
    from plugins.vision_runtime import decode_detections

    meta = LetterboxMeta(0.5, 100.0, 50.0, 1280, 720)
    rows = np.zeros((1, 5, 10), dtype=np.float32)
    rows[0, :, 0] = [200.0, 150.0, 20.0, 20.0, 0.90]
    raw = onnx_runtime.detections_from_output([rows], meta, conf_floor=0.5)
    boxes, scores, classes = decode_detections([raw], meta, 0.5)
    assert np.allclose(boxes[0], [180.0, 180.0, 220.0, 220.0])
    assert scores[0] == pytest.approx(0.90)
    assert int(classes[0]) == 0
