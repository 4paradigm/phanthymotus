"""Optional worker-side pacing for the shared chest RGB stream."""
import os
import queue
import time


def paced_rgb(topic, fps):
    return (os.getenv("MOTUS_A3_PACED_RGB") == "1"
            and topic == "/agibot_a3/camera_chest_front_d457_rgb"
            and 16 <= fps <= 24)


class LatestFrame:
    """One pending image, never replay the previous one. Single consumer."""

    def __init__(self, interval, clock=time.monotonic):
        self.interval = interval
        self.clock = clock
        self.next_start = 0.
        self.expired = 0
        self.replaced = 0
        self.pending = queue.Queue(maxsize=1)

    def offer(self, item, at):
        try:
            self.pending.put_nowait((at, item))
        except queue.Full:
            try:
                self.pending.get_nowait()
                self.replaced += 1
            except queue.Empty:
                pass
            try:
                self.pending.put_nowait((at, item))
            except queue.Full:
                pass

    def take(self, stop):
        # Leave the queued frame replaceable throughout the cooldown. Never
        # sleep in the subscription callback or modify a camera timestamp.
        while not stop.is_set():
            left = self.next_start - self.clock()
            if left <= 0:
                break
            stop.wait(left)
        if stop.is_set():
            raise queue.Empty
        captured, item = self.pending.get(timeout=.1)
        now = self.clock()
        if stop.is_set() or not 0 <= now-captured < self.interval:
            self.expired += 1
            raise queue.Empty
        self.next_start = now + self.interval
        return item
