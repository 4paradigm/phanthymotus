"""Sparse XFeat features for button_locator. Only the shared worker loads the ONNX model."""

from __future__ import annotations

import math
from pathlib import Path
from typing import NamedTuple

import cv2
import numpy as np

from plugins import ort_worker
from plugins.image_input import BadInput


_MODEL = "/models/button_locator/xfeat_backbone.onnx"


def _normalize(vectors, axis):
    return vectors / np.maximum(np.linalg.norm(vectors, axis=axis, keepdims=True), 1e-12)


def _sample(field, xy, width, height):
    """Bilinear sampling of CHW at input pixels, with zero padding and half-cell offset."""
    channels, fh, fw = field.shape
    xy = xy / np.array([width - 1, height - 1], np.float32) * (fw, fh) - 0.5
    base = np.floor(xy).astype(np.int32)
    dx, dy = (xy - base).T
    out = np.zeros((len(xy), channels), np.float32)
    for i, wx in enumerate((1 - dx, dx)):
        for j, wy in enumerate((1 - dy, dy)):
            x, y = base[:, 0] + i, base[:, 1] + j
            valid = (x >= 0) & (x < fw) & (y >= 0) & (y < fh)
            out[valid] += field[:, y[valid], x[valid]].T * (wx * wy)[valid, None]
    return out


def _extract(session, image, top_k):
    h, w = image.shape[:2]
    height, width = max(32, h // 32 * 32), max(32, w // 32 * 32)
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    resized = cv2.resize(image.astype(np.float32), (width, height), interpolation=cv2.INTER_LINEAR)
    blob = np.ascontiguousarray(resized.transpose(2, 0, 1)[None])
    try:
        feats, keypoints, heatmap = session.run(["feats", "keypoints", "heatmap"], {"image": blob})
    except ort_worker.OrtWorkerError as exc:
        raise BadInput("XFeat CPU inference failed") from exc
    logits = keypoints[0]
    _, fh, fw = logits.shape
    prob = np.exp(logits - logits.max(axis=0))
    prob /= prob.sum(axis=0)
    kpmap = (prob[:64].transpose(1, 2, 0).reshape(fh, fw, 8, 8)
             .transpose(0, 2, 1, 3).reshape(fh * 8, fw * 8))
    peaks = cv2.dilate(kpmap, np.ones((5, 5), np.uint8))
    ys, xs = np.nonzero((kpmap == peaks) & (kpmap > 0.05))
    xy = np.column_stack((xs, ys)).astype(np.float32)
    scores = kpmap[ys, xs] * _sample(heatmap[0], xy, width, height)[:, 0]
    xy = xy[np.argsort(-scores)[:top_k]]
    desc = _sample(_normalize(feats[0], 0), xy, width, height)
    xy *= (w / width, h / height)
    return xy, _normalize(desc, 1)


def _views(session, template, zoom):
    th, tw = template.shape[:2]
    if zoom > 1.0:
        template = cv2.resize(template, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_CUBIC)
    h, w = template.shape[:2]
    for angle in range(0, 360, 45):
        matrix = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1)
        rw, rh = np.rint(np.abs(matrix[:, :2]) @ [w, h]).astype(int)
        matrix[:, 2] += [(rw - w) / 2, (rh - h) / 2]
        view = cv2.warpAffine(template, matrix, (rw, rh), borderMode=cv2.BORDER_REPLICATE)
        view = cv2.copyMakeBorder(view, 16, 16, 16, 16, cv2.BORDER_REPLICATE)
        xy, desc = _extract(session, view, 512)
        inverse = cv2.invertAffineTransform(matrix)
        xy = ((xy - 16) @ inverse[:, :2].T + inverse[:, 2]) / zoom
        inside = ((xy >= 0) & (xy < (tw, th))).all(axis=1)
        yield angle, xy[inside].astype(np.float32), desc[inside]


class _Match(NamedTuple):
    score: float
    angle: float
    scale: float
    x: float
    y: float
    inliers: int


def _distance(a, b):
    return abs((a - b + 180) % 360 - 180)


def _candidate(view, live, template_shape, search_shape, target):
    angle, points, descriptors = view
    xy, desc = live
    if min(len(points), len(xy)) < 6:
        return None
    sim = descriptors @ desc.T
    src = np.arange(len(points))
    dst = sim.argmax(axis=1)
    mutual = (sim[src, dst] >= 0.78) & (sim.argmax(axis=0)[dst] == src)
    if mutual.sum() < 6:
        return None
    source = points[mutual]
    matrix, mask = cv2.estimateAffinePartial2D(
        source, xy[dst[mutual]], method=cv2.RANSAC, ransacReprojThreshold=3.5, maxIters=2000)
    if matrix is None or mask.sum() < 11:
        return None
    a, b = matrix[:, 0]
    scale = math.hypot(a, b)
    rotation = math.degrees(math.atan2(b, a))
    if not 0.55 <= scale <= 1.85 or _distance(rotation, -angle) > 35:
        return None
    span = np.ptp(source[mask.ravel().astype(bool)], axis=0)
    if math.hypot(*span) < 0.5 * math.hypot(*template_shape):
        return None
    x, y = matrix @ [*target, 1]
    h, w = search_shape
    if not (0 <= x < w and 0 <= y < h):
        return None
    count = int(mask.sum())
    score = min(1.0, 0.5 + 0.5 * (count - 10) / 20)
    # Report the same OpenCV rotation convention as the NCC engine.
    return _Match(score, round(-rotation % 360, 2), round(scale, 4), float(x), float(y), count)


class XFeatMatcher:
    """One CPU session and one set of rotated views per verified template."""

    def __init__(self, cfg):
        self.mode = cfg.get("matcher", "auto")
        if self.mode not in ("auto", "xfeat", "ncc"):
            raise BadInput("matcher must be auto, xfeat or ncc")
        self._cache = {}
        self._session = None
        if self.mode == "ncc":
            return
        # Only the fixed deployment path is trusted. Refuse symlinks in any component.
        path = Path(cfg.get("xfeat_model_path", _MODEL))
        try:
            if path.is_absolute() and path.is_file() and path.resolve(strict=True) == path:
                self._session = ort_worker.get_worker().load(
                    f"button-xfeat-{id(self):x}", str(path), ["CPUExecutionProvider"],
                    options={"intra_op_num_threads": 4})
        except (OSError, RuntimeError, ValueError):
            # Auto and photo-only installations must still work without a usable model.
            self._session = None

    @property
    def available(self):
        return self._session is not None

    def close(self):
        self._cache.clear()
        if self._session is not None:
            self._session.unload()
            self._session = None

    def invalidate(self, name):
        self._cache.pop(name, None)

    def match(self, name, digest, template, search, target):
        """None selects NCC. An XFeat miss is (None, 0), never a second search."""
        if not self.available:
            if self.mode == "xfeat":
                raise BadInput("XFeat unavailable: check xfeat_model_path and CPU worker")
            return None
        zoom = 1.5 if min(template.shape[:2]) < 120 else 1.0
        cached = self._cache.get(name)
        if cached is None or cached[0] != digest:
            cached = (digest, list(_views(self._session, template, zoom)))
            self._cache[name] = cached
        views = cached[1]
        if self.mode == "auto" and not any(len(xy) >= 15 for _, xy, _ in views):
            return None
        # Match feature scales, but keep RANSAC and its pixel thresholds in the original ROI.
        sh, sw = search.shape[:2]
        live_zoom = min(zoom, 1280.0 / max(sh, sw)) if zoom > 1.0 else 1.0
        if live_zoom > 1.01:
            search = cv2.resize(search, None, fx=live_zoom, fy=live_zoom,
                                interpolation=cv2.INTER_LINEAR)
        else:
            live_zoom = 1.0
        xy, desc = _extract(self._session, search, 4096)
        live = (xy / live_zoom, desc)
        hits = [_candidate(v, live, template.shape[:2], (sh, sw), target) for v in views]
        best = max(filter(None, hits), key=lambda hit: hit.inliers, default=None)
        if best is None:
            return None, 0.0
        rival = max((h.score for h in hits if h and _distance(h.angle, best.angle) >= 45),
                    default=0.0)
        return best, round(best.score - rival, 6)
