import hashlib
from pathlib import Path

MODEL_SHA256 = "c319c15e86443ea61f70b40620909d737c47ff2a39381536503ac5c54772f8ac"


def load_detector(weights):
    """Validate operator-provided weights before loading a PyTorch checkpoint."""
    if not weights or not Path(weights).is_file():
        raise ValueError("Missing garment weights. Check the read-only /opt/models mount")
    digest = hashlib.sha256()
    with Path(weights).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != MODEL_SHA256:
        raise ValueError("Garment weights SHA256 mismatch. Check the mounted model")
    from plugins.garment_detection import GarmentDetector
    return GarmentDetector(weights)


def stamp_ns(msg):
    t = msg.header.stamp
    return t.sec * 10**9 + t.nanosec
