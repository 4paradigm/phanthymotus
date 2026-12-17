# Garment detection

Set `plugins.garment.enabled: true` and restart Perception. Stage the pinned
`garment.onnx` in `/models/garment/` or set `GARMENT_MODEL_BASE_URL` to an
approved published directory. The downloader verifies size and SHA-256.
The isolated ORT worker runs the fixed DeepFashion2 YOLOv8s-seg export on CPU
with two threads (640×640 RGB letterbox, opset 12, no embedded NMS).

Connect one JPEG camera to `garment_detection`. Use `info` to inspect the
inferred topics before `start`, loading progress, errors and the latest result
(only when its source timestamp is at most three seconds old). `stop` releases
the subscription and model. Pending frames are overwritten rather than queued.

* `<input>/garment` — `data/json`, schema `garment/1`, source topic, `stamp_ns`,
  `image_size` [width,height] and `objects` (category, confidence, bbox_xyxy).
  Coordinates are original image pixels, origin top left, x right, y down.
* `<input>/garment/overlay_img` — JPEG with boxes for scores ≥0.6, green outline,
  orange sleeve and hem points, cyan references and optional magenta collar.

Use a fixed overhead camera with a single flat short-sleeved shirt, collar up,
and visible margins. Only one confident short-sleeved shirt qualifies for
`outline_px`. Only `status: review_candidates` supplies `candidates_px` and
`references_px`; `collar_px` can be null. Empty, ambiguous, cropped, multi-item
and other-class scenes still return detection status. No depth or arm driver
is required. These are visual measurements, not robot poses.
