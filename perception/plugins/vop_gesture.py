"""Associate a Pose gesture and a VOP observation from the same RGB stream."""
from collections import deque
import math


def _box(record):
    box = record.get("bbox")
    if (not isinstance(box, list) or len(box) != 4
            or not all(isinstance(value, (int, float)) and math.isfinite(value) for value in box)):
        return None
    return box if box[2] > box[0] and box[3] > box[1] else None


def _iou(a, b):
    intersection = (max(0, min(a[2], b[2]) - max(a[0], b[0]))
                    * max(0, min(a[3], b[3]) - max(a[1], b[1])))
    return intersection / ((a[2] - a[0]) * (a[3] - a[1])
                           + (b[2] - b[0]) * (b[3] - b[1]) - intersection)


def _stamp(message):
    try:
        return int(message.get("source_stamp_ns") or 0)
    except (TypeError, ValueError):
        return 0


class GestureLock:
    """One explicitly armed request, with a short pre-roll for Pose events."""

    def __init__(self):
        self.frames = deque(maxlen=60)
        self.events = deque(maxlen=20)
        self.deadline = None
        self.result = {"state": "idle"}

    def arm(self, gesture, now):
        self.events = deque(((t, event) for t, event in self.events if now - t <= .75),
                            maxlen=20)
        self.deadline = now + 5.0
        self.result = {"state": "waiting", "gesture": gesture}
        return self.result

    def status(self, now):
        if self.deadline is not None and now >= self.deadline:
            self.deadline = None
            self.result = {**self.result, "state": "timed_out"}
        return self.result

    def remember(self, event, now):
        if (isinstance(event, dict) and event.get("event") == "gesture_start"
                and _stamp(event) > 0 and _box(event) is not None):
            self.events.append((now, event))

    def observe(self, frame, now, lock):
        if _stamp(frame) > 0:
            self.frames.append(frame)
        if self.status(now)["state"] != "waiting":
            return
        while self.events and now - self.events[0][0] >= .35:
            _, event = self.events.popleft()
            if event.get("gesture") != self.result["gesture"]:
                continue
            track_id, reason = self._match(event)
            if track_id is not None:
                try:
                    lock(track_id)
                except ValueError:
                    reason = "track_no_longer_visible"
                else:
                    self.deadline = None
                    self.result = {**self.result, "state": "selected",
                                   "pose_id": event.get("track"), "track_id": track_id}
                    return self.result
            self.result = {**self.result, "last_rejection": reason}

    def _match(self, event):
        stamp = _stamp(event)
        aligned = (frame for frame in self.frames
                   if frame.get("source_frame_id", "") == event.get("source_frame_id", ""))
        nearest = min(aligned, key=lambda frame: abs(stamp - _stamp(frame)), default=None)
        if nearest is None or abs(stamp - _stamp(nearest)) > 150_000_000:
            return None, "no_time_aligned_frame"
        box = event["bbox"]
        scores = {}
        for obj in nearest["objects"]:
            track_id, candidate = obj.get("track_id"), _box(obj)
            if obj.get("name") == "person" and type(track_id) is int and candidate is not None:
                scores[track_id] = max(_iou(box, candidate), scores.get(track_id, 0))
        ranked = sorted(scores, key=scores.get, reverse=True)
        if not ranked or scores[ranked[0]] < .35:
            return None, "low_overlap"
        if len(ranked) > 1 and scores[ranked[0]] - scores[ranked[1]] < .15:
            return None, "ambiguous"
        return ranked[0], None
