"""Isolated inference process. No ROS, hardware APIs or control policy."""
import json
import math
import sys

from fusion import Face, SpeakerFusion


def detect(jpeg, mesh):
    import cv2
    import numpy as np

    image = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("invalid JPEG")
    h, w = image.shape[:2]
    result = mesh.process(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    faces = []
    for landmarks in result.multi_face_landmarks or []:
        points = landmarks.landmark

        def distance(a, b):
            return math.hypot((points[a].x - points[b].x) * w, (points[a].y - points[b].y) * h)

        eyes = distance(33, 263)
        x = (points[33].x + points[263].x) / 2
        y = (points[33].y + points[263].y) / 2
        if eyes < 24 or not (0 < x < 1 and 0 < y < 1 and 0 < points[13].y < 1 and 0 < points[14].y < 1):
            continue
        gap = distance(13, 14) / eyes
        if math.isfinite(gap) and 0 <= gap <= .65:
            faces.append(Face(x, y, eyes / w, gap))
    return faces



def read_exact(stream, size):
    """完整读取指定字节数，避免管道短读导致音频块不完整或图像截断。"""
    buf = bytearray()
    while len(buf) < size:
        chunk = stream.read(size - len(buf))
        if not chunk:
            return None
        buf.extend(chunk)
    return bytes(buf)


def main():
    import mediapipe as mp
    import webrtcvad
    import numpy as np

    fusion = SpeakerFusion()
    with mp.solutions.face_mesh.FaceMesh(static_image_mode=True, max_num_faces=5,
                                         min_detection_confidence=.6) as mesh:
        print("ready", flush=True)
        while header := sys.stdin.buffer.readline():
            stamp, count, playback = json.loads(header)
            if not 0 < count <= 4194304:
                raise ValueError("invalid image length")
            pcm = read_exact(sys.stdin.buffer, 3200)  # last five 20 ms mono frames
            if pcm is None:
                return
            jpeg = read_exact(sys.stdin.buffer, count)
            if jpeg is None:
                return
            vad = webrtcvad.Vad(2)  # Overlapping audio windows must not reuse VAD history.
            voiced = []
            for i in range(0, len(pcm), 640):
                block = pcm[i:i+640]
                rms2 = np.mean(np.frombuffer(block, dtype="<i2").astype(np.float32)**2)
                voiced.append(bool(vad.is_speech(block, 16000) and rms2 >= 120**2))
            audio = "playback" if playback else "speech" if sum(voiced) >= 3 and voiced[-1] else "quiet"
            # Keep tracking visible faces between turns, even while TTS is active.
            faces = detect(jpeg, mesh)
            result = fusion.update(stamp, faces, audio)
            print(json.dumps(dict(result, audio=audio), allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
