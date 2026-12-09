"""CPU ONNX Runtime backend for the vop card.

The A3 Thor validation image cannot use the Orin TensorRT engine bundles, so
this module runs a YOLO-family ONNX model through onnxruntime instead. It
accepts both layouts vop needs to see:

* an NMS-free YOLO26/YOLOE head, already shaped as
  ``[x1, y1, x2, y2, score, class, ...]`` per row;
* a classic YOLOv8 head shaped ``(1, 4 + classes, candidates)``, which is
  decoded and NMS-filtered here.

The output of ``infer`` is deliberately the same raw-row form the TensorRT
session returns, so ``vision_runtime.decode_detections`` keeps doing the final
score filter and the rest of vop stays backend-neutral.
"""

from __future__ import annotations

import os
from uuid import uuid4

import numpy as np

from .ort_worker import get_worker
from .vision_runtime import (
    LetterboxMeta,
    VisionDecodeError,
    _looks_like_detection_rows,
    letterbox,
    to_blob,
)


def _nms(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float) -> list[int]:
    """Greedy NMS over xyxy boxes, returning indices into the input arrays."""
    if len(boxes) == 0:
        return []
    x1, y1, x2, y2 = boxes.T
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = scores.argsort()[::-1]
    keep: list[int] = []
    while order.size:
        index = int(order[0])
        keep.append(index)
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(x1[index], x1[rest])
        yy1 = np.maximum(y1[index], y1[rest])
        xx2 = np.minimum(x2[index], x2[rest])
        yy2 = np.minimum(y2[index], y2[rest])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        union = areas[index] + areas[rest] - inter
        iou = np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)
        order = rest[iou <= iou_threshold]
    return keep


def _standard_rows(
    rows: np.ndarray, meta: LetterboxMeta, conf_floor: float, iou_threshold: float
) -> np.ndarray:
    """Decode a classic YOLO head into vop's row layout."""
    scores_all = rows[:, 4:]
    classes = scores_all.argmax(axis=1)
    scores = scores_all[np.arange(scores_all.shape[0]), classes]
    keep = scores >= conf_floor
    if not np.any(keep):
        return np.empty((0, 6), dtype=np.float32)

    boxes = rows[keep, :4].astype(np.float32)
    scores = scores[keep].astype(np.float32)
    classes = classes[keep].astype(np.float32)
    boxes = np.column_stack([
        boxes[:, 0] - boxes[:, 2] / 2.0,
        boxes[:, 1] - boxes[:, 3] / 2.0,
        boxes[:, 0] + boxes[:, 2] / 2.0,
        boxes[:, 1] + boxes[:, 3] / 2.0,
    ])

    selected: list[int] = []
    for cls in np.unique(classes):
        index = np.flatnonzero(classes == cls)
        for local in _nms(boxes[index], scores[index], iou_threshold):
            selected.append(int(index[local]))
    if not selected:
        return np.empty((0, 6), dtype=np.float32)

    selected = np.asarray(selected, dtype=np.int32)
    selected = selected[np.argsort(scores[selected])[::-1]]
    boxes = boxes[selected]
    return np.column_stack([boxes, scores[selected], classes[selected]]).astype(np.float32)


def detections_from_output(
    outputs,
    meta: LetterboxMeta,
    *,
    conf_floor: float = 0.05,
    iou_threshold: float = 0.45,
) -> np.ndarray:
    """Turn one ONNX output into rows ``[x1, y1, x2, y2, score, class]``."""
    candidates = outputs if isinstance(outputs, (list, tuple)) else [outputs]
    if not candidates:
        raise VisionDecodeError("ONNX model returned no outputs")

    arrays = []
    for candidate in candidates:
        array = np.asarray(candidate)
        if array.ndim == 3 and array.shape[0] == 1:
            array = array[0]
        if array.ndim == 2:
            arrays.append(array)

    for array in arrays:
        if _looks_like_detection_rows(array) and (
            array.shape[1] <= 6 or array.shape[0] >= array.shape[1]
        ):
            return array.astype(np.float32)

    if not arrays:
        raise VisionDecodeError(
            "ONNX model returned no 2-D detection output"
        )

    array = arrays[0]
    rows = array.T if array.shape[0] < array.shape[1] else array
    if rows.shape[1] < 5:
        raise VisionDecodeError(
            f"ONNX output {array.shape} has no box/score columns"
        )
    if _looks_like_detection_rows(rows):
        return rows.astype(np.float32)
    return _standard_rows(rows, meta, conf_floor, iou_threshold)


def providers_from_env() -> list[str]:
    """ONNX Runtime providers, CPU-only unless explicitly widened."""
    configured = os.environ.get("VOP_ONNX_PROVIDERS", "").strip()
    if configured:
        return [item.strip() for item in configured.split(",") if item.strip()]
    return ["CPUExecutionProvider"]


class OnnxDetectionSession:
    """One ONNX model plus the letterbox that feeds it."""

    def __init__(
        self,
        model_path: str,
        *,
        class_names: list[str] | None = None,
        providers: list[str] | None = None,
    ):
        self._model_path = model_path
        self._class_names = [str(name) for name in (class_names or [])]
        self._session = get_worker().load(
            f"vop:{uuid4().hex}", model_path, providers or providers_from_env()
        )
        try:
            self._input = self._session.get_inputs()[0]
            shape = list(self._input.shape)
            self._in_h = int(shape[2]) if len(shape) > 3 and isinstance(shape[2], int) else 640
            self._in_w = int(shape[3]) if len(shape) > 3 and isinstance(shape[3], int) else 640
        except Exception:
            self.close()
            raise

    @property
    def input_size(self) -> tuple[int, int]:
        return self._in_w, self._in_h

    @property
    def output_names(self) -> list[str]:
        return [output.name for output in self._session.get_outputs()]

    @property
    def class_names(self) -> list[str]:
        return list(self._class_names)

    @property
    def metadata(self) -> dict:
        return {
            "backend": "onnxruntime",
            "model": self._model_path,
            "input": [self._in_w, self._in_h],
            "providers": self._session.get_providers(),
        }

    def close(self) -> None:
        self._session.unload()

    def infer(self, frame: np.ndarray) -> tuple[list, LetterboxMeta]:
        canvas, meta = letterbox(frame, self._in_w, self._in_h)
        blob = to_blob(canvas, np.float32)
        outputs = self._session.run(None, {self._input.name: blob})
        return [detections_from_output(outputs, meta, conf_floor=0.05)], meta
