"""Join completed dialogue turns to observations at capture time, never ASR return time."""
from collections import deque
import json
import math
import threading
import time


def number(value):
    return type(value) in (int, float) and math.isfinite(value)


class TurnBinder:
    """One ASR node, one camera. No audio, image, name or transcript retention."""

    def __init__(self):
        self.lock = threading.Lock()
        self.events = deque(maxlen=1800)
        self.epoch = None
        self.session = self.previous = None
        self.last_end = 0.

    def receive(self, msg):
        try:
            e = json.loads(msg.data)
            ts, epoch = e["timestamp"], e["track_epoch"]
            if (e["schema"] != "motus.visible_speaker/1" or not number(ts)
                    # .05 earliness tolerates a producer clock slightly fast;
                    # zero tolerance would drop every such frame.
                    or not -.05 <= time.time() - ts <= .5 or not isinstance(epoch, str)
                    or len(epoch) != 32 or any(c not in "0123456789abcdef" for c in epoch)):
                return
            reason = e["reason"]
            if not isinstance(reason, str):
                return
            target = x = None
            if reason == "speaking":
                target, x = e["target"], e["x"]
                if (e["audio"] != "speech" or type(target) is not int or not 0 < target < 2**63
                        or not number(x) or not 0 <= x <= 1):
                    return
            with self.lock:
                if self.events and ts <= self.events[-1][0]:
                    return
                if self.epoch != epoch:
                    self.events.clear()
                    self.previous = None
                    self.epoch = epoch
                self.events.append((ts, reason, target, x))
        except (KeyError, TypeError, ValueError, OverflowError):
            return

    def bind(self, start, end, session, robot_speaking):
        if not isinstance(session, str) or not session:
            return {"state": "unavailable"}
        with self.lock:
            if session != self.session:
                self.session, self.previous, self.last_end = session, None, 0.
            if not (number(start) and number(end) and 0 < start < end and end > self.last_end
                    and 0 <= time.time() - end <= 10 and end - start <= 30):
                return {"state": "unavailable"}
            self.last_end = end
            window = [row for row in self.events if start <= row[0] <= end]
            if robot_speaking or any(r[1] == "playback" for r in window):
                # AEC may still yield an interrupt, but never assign it to a face.
                return {"state": "overlap"}
            hits = [r for r in window if r[2] is not None]
            ids = {r[2] for r in hits}
            if len(ids) > 1 or any(r[1] in ("multiple_speakers", "ambiguous_tracks", "crowd")
                                   for r in window):
                return {"state": "ambiguous"}
            if (len(hits) < 2 or not any(.02 <= b[0] - a[0] <= .25
                                         for a, b in zip(hits, hits[1:]))):
                return {"state": "unavailable"}
            key = hits[-1][2]
            changed = self.previous is not None and self.previous != key
            self.previous = key
            return {"state": "bound", "track": f"{self.epoch}:{key}",
                    "x": hits[-1][3], "changed": changed}
