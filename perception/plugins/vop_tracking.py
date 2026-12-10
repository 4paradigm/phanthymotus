"""ByteTrack association adapted to VOP's TensorRT detections and real frame time.

Algorithm reference: https://github.com/FoundationVision/ByteTrack
"""
from __future__ import annotations

import logging
from itertools import count

import lap
import numpy as np


_LOG = logging.getLogger(__name__)
LOW_CONFIDENCE = 0.1
STRONG_CONFIDENCE = 0.25
NEW_TRACK_CONFIDENCE = 0.30
LOCK_MEMORY_SECONDS = 20.0


class _Track:
    def __init__(self, box: np.ndarray, class_id: int, now: float):
        self.class_id = class_id
        self.predicted_at = now
        self.last_seen = now
        self.missed_frames = 0
        self.active = True
        self.mean = np.r_[self._measurement(box), np.zeros(4)]
        scale = max(self.mean[3], 1.0)
        # Each measured axis and its velocity form an independent 2x2 block.
        # Keep those blocks separately to avoid a tiny threaded BLAS solve
        # for every detection on Jetson.
        self._position_variance = np.full(4, (0.1 * scale) ** 2)
        self._velocity_variance = np.full(4, scale ** 2)
        self._position_velocity_covariance = np.zeros(4)

    @staticmethod
    def _measurement(box: np.ndarray) -> np.ndarray:
        return np.r_[(box[:2] + box[2:]) / 2, box[2:] - box[:2]]

    @property
    def box(self) -> np.ndarray:
        center = self.mean[:2]
        radius = np.maximum(self.mean[2:4], 1e-3) / 2
        return np.r_[center - radius, center + radius]

    def predict(self, now: float) -> None:
        dt = now - self.predicted_at
        acceleration_variance = max(self.mean[3], 1.0) ** 2
        position_step = dt ** 2 / 2
        self.mean[:4] += dt * self.mean[4:]
        self._position_variance += (
            2 * dt * self._position_velocity_covariance
            + dt ** 2 * self._velocity_variance
            + acceleration_variance * position_step ** 2
        )
        self._position_velocity_covariance += (
            dt * self._velocity_variance + acceleration_variance * position_step * dt
        )
        self._velocity_variance += acceleration_variance * dt ** 2
        self.predicted_at = now

    def correct(self, box: np.ndarray, now: float) -> None:
        measurement = self._measurement(box)
        noise = max(0.05 * measurement[3], 0.1) ** 2
        innovation_variance = self._position_variance + noise
        position_gain = self._position_variance / innovation_variance
        velocity_gain = self._position_velocity_covariance / innovation_variance
        innovation = measurement - self.mean[:4]
        self.mean[:4] += position_gain * innovation
        self.mean[4:] += velocity_gain * innovation
        self._velocity_variance -= velocity_gain * self._position_velocity_covariance
        # Equivalent to the Joseph update for each independent block, with
        # no subtraction of nearly equal position variances.
        self._position_velocity_covariance *= noise / innovation_variance
        self._position_variance = position_gain * noise
        self.last_seen = now
        self.missed_frames = 0
        self.active = True


def _associate(tracks, boxes, classes, detection_indices, min_iou):
    """Globally assign eligible detections to predictions within the IoU gate."""
    if not tracks or not len(detection_indices):
        return {}
    track_ids = list(tracks)
    predictions = np.stack([track.box for track in tracks.values()])[:, None, :]
    detections = boxes[detection_indices][None, :, :]
    overlap = np.maximum(0, np.minimum(predictions[..., 2:], detections[..., 2:])
                         - np.maximum(predictions[..., :2], detections[..., :2])).prod(axis=2)
    union = ((predictions[..., 2:] - predictions[..., :2]).prod(axis=2)
             + (detections[..., 2:] - detections[..., :2]).prod(axis=2) - overlap)
    iou = np.divide(overlap, union, out=np.zeros_like(overlap), where=union > 0)
    track_classes = np.asarray([track.class_id for track in tracks.values()])
    same_class = track_classes[:, None] == classes[detection_indices]
    cost = np.where(same_class, 1.0 - iou, 2.0)
    _, assignment, _ = lap.lapjv(cost, extend_cost=True, cost_limit=1.0 - min_iou)
    return {int(detection_indices[column]): track_ids[row]
            for row, column in enumerate(assignment) if column >= 0}


class VOPTracker:
    """Two-stage ByteTrack matching, with IDs scoped to one VOP stream."""

    def __init__(self, max_lost_frames: int = 30):
        self._max_lost_frames = max_lost_frames
        self._next_id = count(1)
        self._tracks: dict[int, _Track] = {}
        self.locked_id = None
        self._appearance = None
        self._recovery_candidate_id = None

    def lock(self, track_id: int) -> None:
        track = self._tracks.get(track_id)
        if track is None or not track.active:
            raise ValueError("Select an active track ID")
        if self.locked_id != track_id:
            self.locked_id = track_id
            self._appearance = None
            self._recovery_candidate_id = None

    def unlock(self) -> None:
        self.locked_id = None
        self._appearance = None
        self._recovery_candidate_id = None

    def _has_clear_visible_match(self, track, boxes, classes, high, ordinary_match, frame_width) -> bool:
        if not track.active or ordinary_match is None:
            return False
        # Keep the ordinary association when only one detection can take this
        # track. Appearance is used to resolve ambiguity or recover a lost ID.
        targets = high[classes[high] == track.class_id]
        prediction = track.box
        candidates = boxes[targets]
        intersection = np.maximum(
            0, np.minimum(candidates[:, 2:], prediction[2:])
            - np.maximum(candidates[:, :2], prediction[:2]),
        ).prod(axis=1)
        union = (np.prod(candidates[:, 2:] - candidates[:, :2], axis=1)
                 + np.prod(prediction[2:] - prediction[:2]) - intersection)
        eligible = (union > 0) & (intersection >= .2 * union)
        primary = boxes[ordinary_match]
        competitors = candidates[eligible & (targets != ordinary_match)]
        if not len(competitors):
            return True
        if frame_width is None:
            return False
        # At a horizontal edge the detector can emit both a clipped body box
        # and a nested box for a visible part. Keep the full match in that case.
        edge = 4.
        shares_left = (prediction[0] <= edge and primary[0] <= edge
                       and np.all(competitors[:, 0] <= edge))
        shares_right = (prediction[2] >= frame_width - edge and primary[2] >= frame_width - edge
                        and np.all(competitors[:, 2] >= frame_width - edge))
        if not (shares_left or shares_right):
            return False
        overlap = np.divide(intersection, union, out=np.zeros_like(intersection), where=union > 0)
        primary_overlap = overlap[targets == ordinary_match][0]
        if primary_overlap < .55 or np.any(overlap[eligible & (targets != ordinary_match)] > primary_overlap - .1):
            return False
        sizes = competitors[:, 2:] - competitors[:, :2]
        primary_size = primary[2:] - primary[:2]
        contained = np.maximum(
            0, np.minimum(primary[2:], competitors[:, 2:])
            - np.maximum(primary[:2], competitors[:, :2]),
        ).prod(axis=1)
        return bool(np.all((sizes[:, 0] >= .8 * primary_size[0])
                           & (sizes[:, 1] <= .8 * primary_size[1])
                           & (contained >= .92 * sizes.prod(axis=1))))

    def _locked_match(self, track, boxes, scores, classes, feature):
        if feature is None:
            return {}
        candidates = np.flatnonzero((classes == track.class_id) & (scores >= STRONG_CONFIDENCE))
        if track.missed_frames <= self._max_lost_frames:
            centers = (boxes[candidates, :2] + boxes[candidates, 2:]) / 2
            scale = max(track.mean[2:4].max(), 1.)
            distances = np.linalg.norm(centers - track.mean[:2], axis=1) / scale
            candidates = candidates[distances <= 1.5]
        if not len(candidates):
            return {}
        ranked = []
        for index in candidates:
            descriptor = feature(boxes[index])
            if descriptor is not None:
                ranked.append((float(np.dot(self._appearance, descriptor)), int(index)))
        ranked.sort(reverse=True)
        if not ranked or ranked[0][0] < .85:
            return {}
        if len(ranked) > 1 and ranked[0][0] - ranked[1][0] < .06:
            return {}
        return {ranked[0][1]: self.locked_id}

    @property
    def lock_state(self):
        if self.locked_id is None:
            return "unlocked"
        return "locked" if self._appearance is not None else "pending"

    def _initialize_appearance(self, strong, boxes, classes, feature):
        if self.lock_state != "pending" or feature is None:
            return
        track = self._tracks[self.locked_id]
        if not track.active:
            return
        index = next((i for i, track_id in strong.items() if track_id == self.locked_id), None)
        if index is None:
            return
        box = boxes[index]
        neighbors = boxes[classes == track.class_id]
        overlap = np.maximum(0, np.minimum(neighbors[:, 2:], box[2:])
                             - np.maximum(neighbors[:, :2], box[:2])).prod(axis=1)
        area = np.prod(box[2:] - box[:2])
        if area <= 0 or np.count_nonzero(overlap > .25 * area) > 1:
            return
        match = _associate({self.locked_id: track}, boxes, classes, [index], min_iou=.5)
        if match:
            self._appearance = feature(box)
            if self._appearance is not None:
                _LOG.info("VOP track %d appearance lock initialized", self.locked_id)

    def update(self, boxes, scores, classes, now: float, confidence: float,
               feature=None, *, frame_width=None) -> dict[int, int]:
        remembered_id = self.locked_id if self.lock_state == "locked" else None
        if remembered_id is not None and now - self._tracks[remembered_id].last_seen > LOCK_MEMORY_SECONDS:
            _LOG.info("VOP track %d appearance memory expired", remembered_id)
            self.unlock()
            remembered_id = None
        self._tracks = {
            track_id: track for track_id, track in self._tracks.items()
            if track.missed_frames <= self._max_lost_frames or track_id == remembered_id
        }
        if self.locked_id is not None and self.locked_id not in self._tracks:
            self.unlock()
        motion_tracks = {
            track_id: track for track_id, track in self._tracks.items()
            if track.missed_frames <= self._max_lost_frames
        }
        for track in motion_tracks.values():
            track.predict(now)

        high = np.flatnonzero(scores >= STRONG_CONFIDENCE)
        low = np.flatnonzero((scores < STRONG_CONFIDENCE) & (scores >= LOW_CONFIDENCE))
        locked = self._tracks.get(self.locked_id) if self.lock_state == "locked" else None
        strong = _associate(motion_tracks, boxes, classes, high, min_iou=.2)
        recovery_index = None
        if locked is not None:
            ordinary_match = next((i for i, track_id in strong.items() if track_id == self.locked_id), None)
            if not self._has_clear_visible_match(locked, boxes, classes, high, ordinary_match, frame_width):
                ordinary = {key: track for key, track in motion_tracks.items() if key != self.locked_id}
                strong = _associate(ordinary, boxes, classes, high, min_iou=.2)
                candidate = next(iter(self._locked_match(locked, boxes, scores, classes, feature)), None)
                if candidate is not None:
                    candidate_id = strong.get(candidate)
                    if candidate_id is not None and candidate_id == self._recovery_candidate_id:
                        available = high[high != candidate]
                        strong = _associate(ordinary, boxes, classes, available, min_iou=.2)
                        strong[candidate] = self.locked_id
                        _LOG.info("VOP track %d recovered after two matching frames", self.locked_id)
                    else:
                        # Follow the ordinary track ID across frames rather than
                        # the detection index, which can change as scores reorder.
                        recovery_index = candidate
                if locked.active and self.locked_id not in strong.values():
                    _LOG.info("VOP track %d awaiting recovery: ordinary candidate=%s",
                              self.locked_id, ordinary_match)
        self._initialize_appearance(strong, boxes, classes, feature)
        matched = set(strong.values())
        unmatched_active = {
            track_id: track for track_id, track in self._tracks.items()
            if track.active and track_id not in matched and not (locked is not None and track_id == self.locked_id)
        }
        weak = _associate(unmatched_active, boxes, classes, low, min_iou=0.5)
        matched.update(weak.values())
        for track_id, track in self._tracks.items():
            track.active = track_id in matched
            if not track.active:
                track.missed_frames += 1
        for index, track_id in {**strong, **weak}.items():
            if track_id in motion_tracks:
                self._tracks[track_id].correct(boxes[index], now)
            else:
                self._tracks[track_id] = _Track(boxes[index], int(classes[index]), now)
                _LOG.info("VOP track %d recovered from appearance memory", track_id)
        for index in np.flatnonzero(scores >= NEW_TRACK_CONFIDENCE):
            if index not in strong:
                track_id = next(self._next_id)
                self._tracks[track_id] = _Track(boxes[index], int(classes[index]), now)
                strong[int(index)] = track_id
        self._recovery_candidate_id = strong.get(recovery_index)
        # Return IDs only for detections that pass the caller's output threshold.
        return {index: track_id for index, track_id in {**strong, **weak}.items()
                if scores[index] >= confidence}
