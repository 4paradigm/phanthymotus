"""One frame per request. Only deployment configuration may choose network/volume paths."""
from __future__ import annotations

import asyncio
import io
import os
from dataclasses import dataclass
from typing import Awaitable, Callable

import aiohttp
from PIL import Image


@dataclass(frozen=True)
class Frame:
    jpeg: bytes
    depth: bytes | None = None  # aligned float32/64 optical Z, metres, .npy
    calibration: dict | None = None  # K and T_base_from_cam for this exposure

    def validate(self) -> None:
        if not 4 <= len(self.jpeg) <= 4 << 20 or not self.jpeg.endswith(b"\xff\xd9"):
            raise ValueError("invalid JPEG frame")
        with Image.open(io.BytesIO(self.jpeg)) as image:
            if image.format != "JPEG" or image.width * image.height > 8_500_000:
                raise ValueError("invalid camera image")
            image.load()
        if self.depth is not None and (len(self.depth) > 36 << 20 or not self.depth.startswith(b"\x93NUMPY")):
            raise ValueError("expected aligned optical depth in .npy format")


FrameProvider = Callable[[str], Frame | Awaitable[Frame]]


async def _read(session, url, *, topic=None) -> bytes:
    # The TRON2 MJPEG relay is indefinite. Consume through the first JPEG EOI
    # only, even when multipart headers/markers span reads. No camera redirects.
    params = {"topic": topic, "quality": "80", "rotate": "0"} if topic else None
    async with session.get(url, params=params, allow_redirects=False) as response:
        if response.status != 200:
            raise RuntimeError("frame source unavailable")
        buf = bytearray()
        async for chunk in response.content.iter_chunked(65536):
            offset = max(0, len(buf) - 1)
            buf.extend(chunk)
            if topic:
                end = buf.find(b"\xff\xd9", offset)
                if end >= 0:
                    start = buf.find(b"\xff\xd8", 0, end)
                    if start < 0:
                        raise ValueError("invalid MJPEG stream")
                    return bytes(buf[start:end+2])
            if len(buf) > (4 << 20 if topic else 36 << 20):
                raise ValueError("camera response too large")
        if topic:
            raise ValueError("missing camera frame")
        return bytes(buf)


async def camera_frame(label: str) -> Frame:
    """Use the left wrist at grasp; head for localization and post-place judgment.

    RSI_DEPTH_BRIDGE_URL, when configured, must serve a registered, current head
    depth map per GET. A broken configured bridge is not an RGB-only deployment.
    """
    base = os.environ.get("TRON2_CAMERA_BASE_URL", "").rstrip("/")
    if not base:
        raise RuntimeError("TRON2_CAMERA_BASE_URL required")
    wrist = label == "grasp"
    topic = ("/camera/left/color/image_rect_raw/compressed" if wrist
             else "/camera/top/color/image_raw/compressed")
    depth = None if wrist else os.environ.get("RSI_DEPTH_BRIDGE_URL")
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=4)) as session:
        rgb = _read(session, base + "/stream", topic=topic)
        if not depth:
            return Frame(await rgb)
        image, z = await asyncio.gather(rgb, _read(session, depth))
        return Frame(image, z)
