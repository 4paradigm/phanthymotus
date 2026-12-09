#!/usr/bin/env python3
"""
plugins/pose.py — PosePerceptionPlugin: COCO-17 human keypoints + action labels.

Subscribes to an `image/jpeg` topic, runs a prebuilt TensorRT pose engine
through `utils.tensorrt_runtime` (letterbox and decode in
`plugins/vision_runtime.py`, exactly as vop and visual_depth do), and publishes
what each person in frame is doing. Multi-instance, one instance per input
topic.

**Three output topics, not one, and that is the design.** agent-core copies the
*whole* message of a subscribed topic into the event bus as event text
(`agent-core/src/topic_subscriber.py`), so every byte published on the topic
wired to `decision_core` is a byte of LLM context on every frame. 17 keypoints x
3 floats x N people at 5 fps does not fit in that budget, and the skeleton is
useless to a text model anyway — but it is exactly what the dashboard wants to
draw. So the fat payload goes somewhere the LLM does not subscribe:

    {input}/poses                data/json      lean: action + bbox + centre
    {input}/poses/skeleton       sensor/pose2d   full keypoints, for the renderer
    {input}/poses/overlay_img    image/jpeg      skeleton drawn on the frame (opt-in)

A dashboard renderer only ever sees one topic — `detail-panel.js` opens a single
`/ws/bus/{topic}` for the selected port — so an overlay cannot be assembled in
the browser from two of them. Hence the third topic, which costs a draw and a
JPEG encode per frame and is therefore off by default.

The engine loads lazily on the first `start`, like visual_depth: on an 8 GB Orin
already running vop, depth, OCR, ASR and TTS, memory rather than GPU time is the
binding constraint, so an enabled-but-unwired card must cost nothing.

Action labels come from `plugins/pose_action.py` — pure numpy, no second model
and no second inference runtime. That is not a shortcut: a second ONNX Runtime
in this process shares one provider bridge with the first and SIGSEGVs the whole
of perception on jp5.11 (see plugins/kokoro_worker.py).
"""

from __future__ import annotations

from collections import deque
import gc
import json
import logging
import os
import queue
import threading
import time
from typing import Optional

import numpy as np
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy
from sensor_msgs.msg import CompressedImage
from std_msgs.msg import String

from utils.ros_lifecycle import dispose_node

from plugins.image_input import BadInput, load_image_bytes
from plugins.pose_action import (
    ACTION_LABELS_ZH,
    DEFAULT_THRESHOLDS,
    POSTURE_LABELS_ZH,
    TEMPORAL_ACTIVITIES,
    PoseFrame,
    PoseTracker,
    action_catalogue,
)
from plugins.pose_stgcn import (
    BACKENDS,
    DEFAULT_MIN_SCORE,
    DEFAULT_WINDOW_S,
    MIN_MOTION,
    PRENORM_MODE,
    action_vocabulary,
    build_backend,
)
from plugins.hand_gesture import (
    DEFAULT_HAND_GESTURES,
    GESTURE_LABELS_ZH,
    classify as classify_hand,
    gesture_catalogue,
)
from plugins.gesture_events import (
    DEFAULT_COOLDOWN_S,
    DEFAULT_GESTURES,
    DEFAULT_HOLD_S,
    DEFAULT_RELEASE_S,
    OPTIONAL_GESTURES,
    GestureEventTracker,
)
from plugins.hand_runtime import (
    DEFAULT_MIN_FOREARM_PX,
    HAND_KEYPOINTS,
    N_HAND_KEYPOINTS,
    DEFAULT_HAND_CONFIDENCE,
    DEFAULT_HAND_HOLD_S,
    HandChannel,
    hands_in_frame,
    merge_keypoints,
    merged_keypoint_names,
    merged_skeleton,
)
from plugins.vision_runtime import COCO_KEYPOINTS, COCO_SKELETON, N_KEYPOINTS

log = logging.getLogger(__name__)

_LOW_LAT_QOS = QoSProfile(
    reliability=ReliabilityPolicy.BEST_EFFORT,
    history=HistoryPolicy.KEEP_LAST,
    depth=2,
    durability=DurabilityPolicy.VOLATILE,
)

_PUB_QOS = QoSProfile(
    reliability=ReliabilityPolicy.BEST_EFFORT,
    history=HistoryPolicy.KEEP_LAST,
    depth=10,
    durability=DurabilityPolicy.VOLATILE,
)

# Where a topic-less card publishes. Fixed, because with no input topic there is
# nothing to derive it from — same rule as vop's /perception/vop.
DEFAULT_OUTPUT_TOPIC = "/perception/pose"

# Instance key for the topic-less card, mirroring vop's and tts's.
_DEFAULT_INSTANCE = "_default"

# `s` rather than `n`, chosen deliberately: keypoint precision is not a cosmetic
# property here, it is the input to the action rules. A noisy wrist breaks the
# reversal count that distinguishes waving from reaching, and a noisy hip breaks
# the drop ratio that distinguishes a fall from lying down — so the 57.2 → 63.0
# mAP(pose) step buys fewer misjudged actions, not prettier skeletons. Costs
# ~12 MB more resident and ~8 ms more per frame than `n` (see README).
DEFAULT_MODEL = "yolo26s-pose"

KEYPOINT_LEVELS = ("off", "compact", "full")

#: Values that used to mean "on". The channel was briefly a three-way choice
#: — off / keypoints / keypoints-and-names — and that was a distinction only
#: its author could care about: naming a shape is arithmetic on keypoints that
#: have already been computed, so there was never a reason to offer the joints
#: without the names. A card saved while it was offered keeps working, the
#: same way the withdrawn `stgcn` backend is carried onto its replacement.
_HANDS_ON_ALIASES = ("keypoints", "gesture", "on", "true", "yes", "1")

#: Input size of the published hand engine, for `info`. Not configurable: the
#: crop is sized to land the hand on a *fraction* of this, so a mismatched
#: engine moves the hand out of the band it was measured in.
HAND_MODEL = "rtmpose-m-hand5"

# What the card offers. `stgcn` is deliberately NOT here, although
# `build_backend` can still construct it for tests and deliberate experiments.
#
# Offering it would be offering a foot-gun: alone it has no `standing` and no
# `sitting` class, because NTU-60 is built from actions and a motionless person
# is not one — so every stationary person comes back `unknown`. Worse, a static
# clip does not make it abstain: fed 100 identical frames of a real person lying
# on pavement it returns NTU's "play with phone/tablet" at **0.997** with an
# entropy of 0.03. It is not unsure, it is confidently wrong, because "no action"
# is not an answer the label space contains.
#
# Same call as vop's `classes` config, which was removed rather than left
# available-but-broken.
ACTION_BACKENDS = ("hybrid", "rules")

# Cards saved before `stgcn` was withdrawn. Migrated rather than refused, the
# way plugins/asr.py migrates the removed `kws` trigger mode: a deployed card
# must keep working after an upgrade, and `hybrid` is what its owner wanted
# anyway — the learned labels, plus the postures that backend cannot produce.
WITHDRAWN_BACKENDS = {"stgcn": "hybrid"}

# Below this, a temporal backend is being starved. ST-GCN++ classifies a clip,
# and at 5 fps a 2.5 s window is 13 real frames resampled up to the engine's 48
# — mostly interpolation. The card does not refuse (a thin window still beats
# no actions at all) but it says so in `info`, because a quietly starved model
# looks like a wrong model.
MIN_FPS_FOR_TEMPORAL_BACKEND = 12


def output_topic_for(input_topic: Optional[str]) -> str:
    """The one place the lean output topic is derived from the input.

    vop learnt this the hard way: built in three places, and the third forgot
    the topic-less case and reported publishing to "None/objects".
    """
    return f"{input_topic}/poses" if input_topic else DEFAULT_OUTPUT_TOPIC


def skeleton_topic_for(input_topic: Optional[str]) -> str:
    return f"{output_topic_for(input_topic)}/skeleton"


def overlay_topic_for(input_topic: Optional[str]) -> str:
    return f"{output_topic_for(input_topic)}/overlay_img"


def gesture_topic_for(input_topic: Optional[str]) -> str:
    """Where the sparse gesture transitions go.

    A fourth topic rather than a field on the lean one, because the lean topic
    publishes every frame and this must publish only on a change — see
    plugins/gesture_events.py for why that distinction is the whole point.
    """
    return f"{output_topic_for(input_topic)}/gesture"


def _gesture_whitelist(value) -> tuple:
    """Normalise the configured gesture whitelist.

    A string is accepted as well as a list because the canvas's config forms
    hand back a comma-separated string for an array field, and an unsplit
    string would become a whitelist of one long nonsense label that matches
    nothing — a silently empty gesture stream.
    """
    if value is None or value == "":
        return tuple(DEFAULT_GESTURES) + tuple(DEFAULT_HAND_GESTURES)
    if isinstance(value, str):
        items = [part.strip() for part in value.split(",")]
    else:
        items = [str(part).strip() for part in value]
    kept = tuple(item for item in items if item)
    return kept or (tuple(DEFAULT_GESTURES) + tuple(DEFAULT_HAND_GESTURES))


def _hands_enabled(value) -> bool:
    """Is the hand channel on? Accepts the old three-way strings."""
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    return str(value).strip().lower() in _HANDS_ON_ALIASES


def _keypoint_level(value) -> str:
    text = str(value or "").strip().lower()
    return text if text in KEYPOINT_LEVELS else "off"


def _compact_keypoints(keypoints: np.ndarray) -> list:
    """[x, y] rounded to whole pixels, for a consumer that wants the pose but
    not three decimal places of it."""
    return [[int(round(float(x))), int(round(float(y)))]
            for x, y, _v in keypoints]


def _full_keypoints(keypoints: np.ndarray) -> list:
    return [[round(float(x), 1), round(float(y), 1), round(float(v), 2)]
            for x, y, v in keypoints]


TOOLS = [
    {
        "name": "pose",
        "type": "processor",
        "multiInstance": True,
        "description": (
            "Human pose and action — COCO-17 keypoints per person plus what they "
            "are doing (standing / sitting / waving / walking / fallen / ...). "
            "Call list_actions for the full label set and what each one means."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": [
                        "start", "stop", "info", "config",
                        "recognize_by_photo", "recognize_by_url",
                        "list_actions",
                    ],
                    "description": "Action to perform",
                },
                "input_topic": {
                    "type": "string",
                    "description": "ROS2 image topic to subscribe (e.g. /hostname/camera/rgb). 可选：不填则卡片以按需模式启动，不订阅摄像头，只服务 recognize_by_photo / recognize_by_url",
                },
                # Same upload mechanism as vop/face: `uploadTo: mcp` posts the
                # file to this service and hands back a path *this* container can
                # open, so no shared mount is needed.
                "image_path": {"type": "string", "format": "file", "accept": "image/*", "uploadTo": "mcp", "description": "图片文件。从卡片上传，或填一个容器可读的路径（如 /uploads/scene.jpg）。常见格式都支持，过大的图会本地缩放"},
                "url": {"type": "string", "description": "图片的 http(s) 地址。下载后本地解码，格式限制同 image_path"},
                "confidence": {"type": "number", "description": "本次识别的人体检测置信度阈值（0-1）。不填则用卡片配置的值"},
            },
            "required": ["action"],
            "x-action-params": {
                "start": {"params": ["input_topic"], "description": "启动。给 input_topic 则持续检测该摄像头话题；不给则以按需模式启动，只服务单张图片"},
                "stop": {"params": [], "description": "Stop detection"},
                "info": {"params": ["input_topic"], "description": "Report state, topics and the action label set"},
                "config": {"params": [], "description": "Update confidence / fps / payload detail / action thresholds"},
                "recognize_by_photo": {
                    "params": ["image_path", "confidence"],
                    "description": "看一张图片里的人在做什么 —— 一次性识别，不需要摄像头也不需要先 start。返回每个人的关键点、画面中的相对位置与姿态标签。注意：挥手、走动、跌倒这类需要时间的动作单张图片判不出来，回复里会列出来",
                },
                "recognize_by_url": {
                    "params": ["url", "confidence"],
                    "description": "同 recognize_by_photo，只是图片来自 http(s)",
                },
                "list_actions": {
                    "params": [],
                    "description": "列出全部动作标签、中文名，以及哪些是「事件」（跌倒）而不是「姿态」。先查这个就知道某个动作问不问得出来",
                },
            },
        },
        "configSchema": {
            # Two rules here, both learned from this card growing to 26 fields
            # of Chinese prose: `title` is the *name* of a setting and
            # `description` is what it does — they were one field, so an
            # explanation of a trade-off became the form's label — and anything
            # only its author would touch is `advanced`, which the config
            # dialog folds away. The reasoning behind each number lives in the
            # code and in perception/README.md, not in a form field.
            "type": "object",
            "properties": {
                # ── everyday ────────────────────────────────────────────────
                "hands": {"type": "boolean", "title": "Hand keypoints and gestures", "description": "21 points per hand, and the shape they make — open palm, fist, pointing, V, OK. Off by default because it loads a second model; naming the shape on top of the points costs nothing. Near range only: calling the robot from across a room is handled by the body gestures below and does not need this.", "default": False, "scope": "instance"},
                "publish_gesture_events": {"type": "boolean", "title": "Send gesture events", "description": "Tell the robot when someone gestures at it. One message when a gesture starts and one when it ends — not every frame.", "default": True, "scope": "instance"},
                "gesture_whitelist": {"type": "array", "items": {"type": "string"}, "title": "Gestures to report", "description": f"Which actions count as gesturing at the robot. Default: {', '.join(DEFAULT_GESTURES + DEFAULT_HAND_GESTURES)}. The last five need `hands: gesture`. Also available: {', '.join(OPTIONAL_GESTURES)}, thumbs_up.", "default": list(DEFAULT_GESTURES + DEFAULT_HAND_GESTURES), "scope": "instance"},
                "confidence": {"type": "number", "minimum": 0.0, "maximum": 1.0, "title": "Person detection threshold", "description": "Lower finds more people and more false ones.", "default": 0.4, "scope": "instance"},
                "fps": {"type": "integer", "minimum": 1, "title": "Frames per second", "description": "How often to look. Below 12 the action model gets too few frames to judge movement, and `info` will say so.", "default": 12, "scope": "instance"},
                "max_persons": {"type": "integer", "minimum": 1, "title": "Max people per frame", "description": "Most confident first when there are more.", "default": 5, "scope": "instance"},
                "publish_overlay": {"type": "boolean", "title": "Draw skeleton on the video", "description": "Publishes a second video stream with the skeleton drawn on it. Costs a draw and a JPEG encode per frame, so it is off unless you want to watch or record it.", "default": False, "scope": "instance"},

                # ── advanced: what gets published ───────────────────────────
                "publish_keypoints": {"type": "string", "enum": list(KEYPOINT_LEVELS), "title": "Body keypoints in the agent stream", "description": "The agent's stream is text the model reads every frame, and a skeleton means nothing to it. The dashboard gets the full skeleton on its own topic either way.", "default": "off", "scope": "instance", "advanced": True},
                "publish_hand_keypoints": {"type": "string", "enum": list(KEYPOINT_LEVELS), "title": "Hand keypoints in the agent stream", "description": "Same trade-off as above, for the 42 hand points.", "default": "off", "scope": "instance", "advanced": True},
                "publish_bbox": {"type": "boolean", "title": "Include pixel boxes", "description": "Adds each person's box in pixels to the agent stream.", "default": True, "scope": "instance", "advanced": True},
                "kpt_confidence": {"type": "number", "minimum": 0.0, "maximum": 1.0, "title": "Joint visibility threshold", "description": "A joint below this is treated as not seen — neither drawn nor used to judge posture. Better than placing it at a guess.", "default": 0.3, "scope": "instance", "advanced": True},

                # ── advanced: gesture timing ────────────────────────────────
                "gesture_hold_s": {"type": "number", "minimum": 0.0, "title": "Hold before reporting (s)", "description": "An arm on its way past the raised position reads as a raised hand for a moment. This is how long it has to stay.", "default": DEFAULT_HOLD_S, "scope": "instance", "advanced": True},
                "gesture_release_s": {"type": "number", "minimum": 0.0, "title": "Gone before ending (s)", "description": "So one dropped frame does not close and immediately reopen the event.", "default": DEFAULT_RELEASE_S, "scope": "instance", "advanced": True},
                "gesture_cooldown_s": {"type": "number", "minimum": 0.0, "title": "Cooldown per person (s)", "description": "Waving in bursts is one request, not one per burst.", "default": DEFAULT_COOLDOWN_S, "scope": "instance", "advanced": True},
                "gesture_min_score": {"type": "number", "minimum": 0.0, "maximum": 1.0, "title": "Gesture score threshold", "description": "Only applies to gestures that come with a score; the geometric ones do not and are never dropped by this.", "default": 0.0, "scope": "instance", "advanced": True},

                # ── advanced: hand channel ──────────────────────────────────
                "hand_interval_s": {"type": "number", "minimum": 0.0, "title": "Hand inference interval (s)", "description": "One hand costs about as much as the whole body pass, so hands run a few times a second rather than every frame. 0 disables the throttle.", "default": 0.25, "scope": "instance", "advanced": True},
                "hand_max_rois": {"type": "integer", "minimum": 1, "title": "Max hands per frame", "description": "Largest hands first — largest means nearest, and a nearer hand is both likelier to be aimed at the robot and the only one fingers can be resolved on.", "default": 2, "scope": "instance", "advanced": True},
                "hand_confidence": {"type": "number", "minimum": 0.0, "maximum": 1.0, "title": "Hand detection threshold", "description": "Separate from the person threshold above — they are different detectors. A raised hand is found at any setting; this mostly decides whether a relaxed hand hanging at the side is picked up.", "default": DEFAULT_HAND_CONFIDENCE, "scope": "instance", "advanced": True},
                "hand_hold_s": {"type": "number", "minimum": 0.0, "title": "Keep a hand after losing it (s)", "description": "One frame where the hand is not found is not the hand going away. Without a grace period a single miss erases it until the next inference, which looks like flickering fingers.", "default": DEFAULT_HAND_HOLD_S, "scope": "instance", "advanced": True},
                "hand_min_forearm_px": {"type": "number", "minimum": 1.0, "title": "Minimum forearm (pixels)", "description": "Below this the person is too far for their hands to be readable. Measured in pixels rather than metres because that depends on the camera's lens; tune it on the robot.", "default": DEFAULT_MIN_FOREARM_PX, "scope": "instance", "advanced": True},

                # ── advanced: action recognition ────────────────────────────
                "action_backend": {"type": "string", "enum": list(ACTION_BACKENDS), "title": "Action recognition", "description": "hybrid uses geometry for posture and a trained model for movement. rules uses geometry only and loads no second model — useful for telling a model mistake apart from a geometry mistake.", "default": "hybrid", "scope": "instance", "advanced": True},
                "action_window_s": {"type": "number", "minimum": 0.2, "title": "Movement look-back (s)", "description": "How much recent movement is used to judge waving and walking.", "default": 1.5, "scope": "instance", "advanced": True},
                "activity_interval_s": {"type": "number", "minimum": 0.0, "title": "Action model interval (s)", "description": "The action model judges a clip, so running it every frame re-reads almost the same input. Posture stays frame-rate regardless.", "default": 0.35, "scope": "instance", "advanced": True},
                "activity_idle_flush_s": {"type": "number", "minimum": 0.0, "title": "Finish action after input pause (s)", "description": "When the image stream pauses, judge the buffered action once. Zero disables this in rolling mode. In segment mode zero starts inference early and confirms the end after at least 0.4 seconds and two configured frame intervals.", "default": 0.0, "scope": "instance", "advanced": True},
                "activity_segment_pause_s": {"type": "number", "minimum": 0.0, "title": "Confirm segment break after pause (s)", "description": "In segment mode, how long frames must pause before cutting a new segment. Exceeding activity_idle_flush_s previews without splitting brief mid-clip stalls.", "default": 0.0, "scope": "instance", "advanced": True},
                "activity_stall_backfill_s": {"type": "number", "minimum": 0.0, "title": "Backfill missed frames after stall (s)", "description": "In segment mode, when pose processing lags by at least this interval, backfill up to 3 buffered frames in bounded pose batches to keep temporal coverage.", "default": 0.0, "scope": "instance", "advanced": True},
                "activity_mode": {"type": "string", "enum": ["rolling", "segment"], "title": "When to recognize an action", "description": "rolling updates actions while video arrives. segment runs periodic sliding-window recognition on continuous streams and full-clip confirmation when input pauses.", "default": "rolling", "scope": "instance", "advanced": True},
                "label_hold": {"type": "integer", "minimum": 1, "title": "Label stability (frames)", "description": "How many frames a new label must win before it replaces the current one. A label flickering several times a second is worse than a steady wrong one.", "default": 3, "scope": "instance", "advanced": True},
                "action_min_score": {"type": "number", "minimum": 0.0, "maximum": 1.0, "title": "Action score threshold", "description": "Falls use a higher bar of their own: a false fall makes the robot drop what it is doing to ask if someone is hurt.", "default": DEFAULT_MIN_SCORE, "scope": "instance", "advanced": True},

                # ── advanced: fall detection, camera-dependent ──────────────
                "fall_drop_ratio": {"type": "number", "minimum": 0.05, "maximum": 1.0, "title": "Fall: hip drop", "description": "How far the hips must drop, as a fraction of standing height. Depends on where the camera is mounted — a lens at 0.4 m and one at 1.2 m measure the same fall differently, so tune this on the robot.", "default": DEFAULT_THRESHOLDS["fall_drop_ratio"], "scope": "instance", "advanced": True},
                "fall_drop_window_s": {"type": "number", "minimum": 0.1, "title": "Fall: drop window (s)", "description": "The drop has to happen within this. Lying down slowly is not a fall.", "default": DEFAULT_THRESHOLDS["fall_drop_window_s"], "scope": "instance", "advanced": True},
                "fall_settle_s": {"type": "number", "minimum": 0.2, "title": "Fall: time on the ground (s)", "description": "How long they must stay down. Bending to pick something up is briefly horizontal too.", "default": DEFAULT_THRESHOLDS["fall_settle_s"], "scope": "instance", "advanced": True},
            },
        },
        "topic_in": [{"format": "image/jpeg", "desc": "camera image input"}],
        "topic_out": [
            {"format": "data/json", "desc": "per-person action labels and positions"},
            {"format": "sensor/pose2d", "desc": "COCO-17 keypoints for the skeleton renderer"},
            {"format": "data/json", "desc": "sparse gesture transitions, one message per change (publish_gesture_events)"},
            {"format": "image/jpeg", "desc": "skeleton drawn on the frame (publish_overlay)"},
        ],
    }
]


# ── ROS2 Node (one per instance/topic) ────────────────────────────────────────

class _PoseNode(Node):
    """Per-topic pose inference node."""

    _LIVE_HOUSEHOLD_ACTION_IDS = frozenset(range(13, 29))
    _segment_backend = None
    _live_segment_interval_s = 0.0
    _live_segment_window_s = 2.5
    _live_segment_min_span_s = 1.5
    _live_segment_min_obs = 8
    _live_segment_ttl_s = 3.0
    _live_segment_min_score = 0.55
    _live_segment_direct_score = 0.64
    _live_segment_confirm_windows = 2
    _live_segment_hh_min_score = 0.60
    _live_segment_hh_direct_score = 0.80
    _live_segment_hh_confirm_windows = 2
    _live_segment_upper_min_ratio = 0.5
    _live_segment_rebind_min_iou = 0.35
    _live_segment_async = True
    _live_segment_activity = None
    _live_segment_activity_at = 0.0
    _live_segment_box = None
    _live_segment_track_id = None
    _last_live_segment_at = 0.0
    _live_segment_count = 0
    _last_live_logged_name = None
    _live_pending_action = None
    _live_generation = 0
    _live_job = None
    _live_worker_thread = None

    def __init__(self, input_topic: Optional[str], model, confidence: float,
                 fps: float, node_suffix: str, *, classifier: PoseActionClassifier,
                 kpt_confidence: float = 0.3, max_persons: int = 5,
                 publish_keypoints: str = "off", publish_bbox: bool = True,
                 publish_overlay: bool = False, label_hold: int = 3,
                 activity_interval_s: float = 0.35,
                 activity_idle_flush_s: float = 0.0,
                 activity_segment_pause_s: float = 0.0,
                 activity_stall_backfill_s: float = 0.0,
                 segment_backend=None,
                 tracker_timeout_s: float = 1.0,
                 gesture_tracker: Optional[GestureEventTracker] = None,
                 publish_gesture_events: bool = True,
                 hand_channel=None, publish_hand_keypoints: str = "off",
                 hand_gestures=()):
        super().__init__(f"pose_{node_suffix}" if node_suffix else "pose")
        # Topic-less is a supported mode, as in vop and tts: a card driven only
        # by recognize_by_photo has no camera, but still wants somewhere to
        # publish so the canvas shows the flow.
        self._input_topic = input_topic or ''
        self._output_topic = output_topic_for(input_topic)
        self._skeleton_topic = skeleton_topic_for(input_topic)
        self._overlay_topic = overlay_topic_for(input_topic)
        self._gesture_topic = gesture_topic_for(input_topic)
        self._model = model
        self._classifier = classifier
        self._confidence = confidence
        self._kpt_confidence = kpt_confidence
        self._max_persons = max(1, int(max_persons))
        self._fps = fps
        self._publish_keypoints = _keypoint_level(publish_keypoints)
        self._publish_bbox = bool(publish_bbox)
        self._publish_overlay = bool(publish_overlay)
        # None when `hands` is off, which is also what keeps the second engine
        # unloaded: the channel owns the session.
        self._hand_channel = hand_channel
        self._publish_hand_keypoints = _keypoint_level(publish_hand_keypoints)
        #: Which hand shapes to name, or empty for keypoints only.
        self._hand_gestures = tuple(hand_gestures or ())
        self._frame_interval = 1.0 / max(fps, 0.1)

        self._activity_interval_s = float(activity_interval_s)
        self._activity_idle_flush_s = max(0.0, float(activity_idle_flush_s))
        self._activity_segment_pause_s = max(0.0, float(activity_segment_pause_s))
        self._activity_stall_backfill_s = max(0.0, float(activity_stall_backfill_s))
        self._backfill_window_s = 0.60
        self._backfill_max_frames = 3
        # Cap each pose infer_batch call to bs<=2 so TensorRT shared scratch
        # stays below the RGB engine's 42.6 MiB pool (bs=4 jumps to 72.7 MiB).
        self._backfill_infer_batch_cap = max(
            1, int(os.environ.get("ACTION_BACKFILL_MAX_BATCH", "2"))
        )
        self._backfill_max_bytes = int(1.5 * 1024 * 1024)
        self._recent_frames = deque(maxlen=20)
        self._recent_frames_bytes = 0
        self._recent_frames_lock = threading.Lock()
        self._last_pose_received_at = 0.0
        self._backfill_triggers = 0
        self._backfill_frames = 0
        self._segment_backend = segment_backend
        self._segment_buffer = None
        self._segment_preview = None
        self._segment_count = 0
        self._last_segment_confirmed_at = 0.0
        self._last_segment_score = 0.0
        if segment_backend is not None:
            def _env_val(key: str, default: str) -> str:
                return (os.environ.get(key) or "").strip() or default
            self._live_segment_interval_s = max(
                0.0, float(_env_val("ACTION_SEGMENT_LIVE_INTERVAL_S", "0.5"))
            )
            self._live_segment_window_s = max(
                0.5, float(_env_val("ACTION_SEGMENT_LIVE_WINDOW_S", "2.5"))
            )
            self._live_segment_min_span_s = max(
                0.2, float(_env_val("ACTION_SEGMENT_LIVE_MIN_SPAN_S", "1.5"))
            )
            self._live_segment_min_obs = max(
                4, int(_env_val("ACTION_SEGMENT_LIVE_MIN_OBS", "8"))
            )
            self._live_segment_ttl_s = max(
                0.5, float(_env_val("ACTION_SEGMENT_LIVE_TTL_S", "3.0"))
            )
            self._live_segment_min_score = max(
                0.0, min(1.0, float(_env_val("ACTION_SEGMENT_LIVE_MIN_SCORE", "0.55")))
            )
            self._live_segment_direct_score = max(
                self._live_segment_min_score,
                min(1.0, float(_env_val("ACTION_SEGMENT_LIVE_DIRECT_SCORE", "0.64"))),
            )
            self._live_segment_confirm_windows = max(
                1, int(_env_val("ACTION_SEGMENT_LIVE_CONFIRM_WINDOWS", "2"))
            )
            self._live_segment_hh_min_score = max(
                0.0, min(1.0, float(_env_val("ACTION_SEGMENT_LIVE_HH_MIN_SCORE", "0.60")))
            )
            self._live_segment_hh_direct_score = max(
                self._live_segment_hh_min_score,
                min(1.0, float(_env_val("ACTION_SEGMENT_LIVE_HH_DIRECT_SCORE", "0.80"))),
            )
            self._live_segment_hh_confirm_windows = max(
                1, int(_env_val("ACTION_SEGMENT_LIVE_HH_CONFIRM_WINDOWS", "2"))
            )
            self._live_segment_upper_min_ratio = max(
                0.0, min(1.0, float(_env_val("ACTION_SEGMENT_LIVE_UPPER_MIN_RATIO", "0.5")))
            )
            self._live_segment_async = (
                _env_val("ACTION_SEGMENT_LIVE_ASYNC", "1") != "0"
            )
        else:
            self._live_segment_interval_s = 0.0
            self._live_segment_async = False
        self._live_lock = threading.Lock()
        self._live_evt = threading.Event()
        self._live_job = None
        self._live_worker_thread = None
        self._live_generation = 0
        self._live_segment_count = 0
        self._reset_live_segment_state()
        self._async_rgb_enabled = (
            segment_backend is not None
            and callable(getattr(segment_backend, "compute_rgb_probs", None))
            and os.environ.get("ACTION_ASYNC_RGB", "1") != "0"
        )
        self._rgb_first_obs = max(4, int(os.environ.get("ACTION_ASYNC_RGB_FIRST", "6")))
        self._rgb_every_obs = max(4, int(os.environ.get("ACTION_ASYNC_RGB_EVERY", "12")))
        self._rgb_cover_ratio = min(
            1.0, max(0.0, float(os.environ.get("ACTION_ASYNC_RGB_COVER", "0.70")))
        )
        self._rgb_lock = threading.Lock()
        self._rgb_evt = threading.Event()
        self._rgb_job = None
        self._rgb_res = None
        self._rgb_last_scheduled = (-1, 0)
        self._rgb_worker_thread = None
        if segment_backend is not None:
            from plugins.pose_segment import SegmentBuffer
            pause = self._activity_idle_flush_s
            if not pause:
                # Let classification overlap the remainder of the quiet period.
                # A transient pause must not discard the start of a segment.
                self._activity_idle_flush_s = max(.15, 2*self._frame_interval)
                pause = max(.4, self._activity_idle_flush_s)
            short_min = 0
            short_quiet = 0.0
            if self._activity_segment_pause_s > 0.0:
                pause = max(pause, self._activity_segment_pause_s)
                short_min = 10
                short_quiet = max(pause, 0.50)
            self._segment_buffer = SegmentBuffer(
                pause, short_min_frames=short_min, short_quiet_s=short_quiet
            )
        self._last_image_received_at = 0.0
        self._idle_finalized_at = 0.0
        self._idle_persons: list = []
        # Most recent raw model output, so `info` can show what it actually
        # scored. "The activity field is empty" is otherwise impossible to tell
        # from "the model was never asked" or "nothing cleared the threshold".
        self._last_prediction: dict = {}
        self._tracker = PoseTracker(history_s=classifier.history_s,
                                   timeout_s=tracker_timeout_s,
                                   min_conf=kpt_confidence,
                                   label_hold=label_hold)

        self._pub = self.create_publisher(String, self._output_topic, _PUB_QOS)
        self._pub_skeleton = self.create_publisher(String, self._skeleton_topic,
                                                   _PUB_QOS)
        # Created only when asked for: an idle publisher is a port the canvas
        # shows as wired and silent, and `publish_overlay` already says why.
        self._pub_overlay = (
            self.create_publisher(CompressedImage, self._overlay_topic, _PUB_QOS)
            if self._publish_overlay else None)

        # Sparse by construction, so its QoS is not the others'. A transition
        # published while a subscriber is momentarily not ready is simply lost
        # under BEST_EFFORT, and unlike a dropped frame there is no next one to
        # make up for it — the stream would then hold an unmatched open for as
        # long as the gesture lasts. RELIABLE costs nothing on a topic that
        # emits a handful of messages a minute.
        self._publish_gesture_events = bool(publish_gesture_events)
        self._gesture_tracker = gesture_tracker
        self._pub_gesture = (
            self.create_publisher(
                String, self._gesture_topic,
                QoSProfile(reliability=ReliabilityPolicy.RELIABLE,
                           history=HistoryPolicy.KEEP_LAST, depth=20,
                           durability=DurabilityPolicy.VOLATILE))
            if (self._publish_gesture_events and gesture_tracker is not None)
            else None)
        #: Last few transitions, so `info` can show what fired. An empty
        #: gesture stream is otherwise indistinguishable between "nobody
        #: gestured", "the whitelist excludes it" and "the dwell never elapsed".
        self._recent_gestures: list = []
        self._gesture_count = 0

        self._sub: Optional[object] = None
        self._frame_queue: queue.Queue = queue.Queue(maxsize=1)
        self._stop_event = threading.Event()
        self._worker: Optional[threading.Thread] = None
        self._last_inference_time = 0.0
        self._detect_count = 0
        self._person_count = 0
        self._last_actions: dict = {}
        self._running = False
        # Serializes start/stop on this node. dispatch() runs on a
        # ThreadingHTTPServer thread and the canvas routinely does
        # config→start→stop→start within seconds; without this two starts can
        # both pass the running check and the second orphans the first's worker.
        # perception/README.md § "Plugin Concurrency".
        self._lifecycle_lock = threading.RLock()
        self._retired = False

    def request_stop(self) -> None:
        """Signal the worker to wind down without taking the lifecycle lock.

        stop() must be able to cancel a start() that is still in progress, so
        the cancellation flag has to be settable while that start holds the lock.
        """
        self._stop_event.set()

    def retire(self) -> dict:
        """Permanently stop this node so a late start() cannot revive it."""
        self._stop_event.set()
        with self._lifecycle_lock:
            self._retired = True
            return self.stop()

    def _status(self) -> dict:
        return {
            "state": "running" if self._running else "idle",
            "input": self._input_topic,
            "output": self._output_topic,
            "skeleton_output": self._skeleton_topic,
            "overlay_output": self._overlay_topic if self._publish_overlay else None,
            "gesture_output": (self._gesture_topic
                               if self._pub_gesture is not None else None),
            "mode": "stream" if self._input_topic else "on_demand",
            "hands": self._hand_channel is not None,
        }

    def start(self) -> dict:
        with self._lifecycle_lock:
            if self._retired or self._running:
                return self._status()
            self._stop_event.clear()
            if self._input_topic and self._sub is None:
                self._sub = self.create_subscription(
                    CompressedImage, self._input_topic, self._image_cb, _LOW_LAT_QOS
                )
                self._worker = threading.Thread(
                    target=self._inference_worker, daemon=True,
                    name=f"pose_worker_{self._input_topic}")
                self._worker.start()
                if self._async_rgb_enabled and self._rgb_worker_thread is None:
                    self._rgb_evt.clear()
                    self._rgb_worker_thread = threading.Thread(
                        target=self._rgb_worker, daemon=True,
                        name=f"pose_rgb_{self._input_topic}")
                    self._rgb_worker_thread.start()
                if (self._segment_backend is not None
                        and self._live_segment_interval_s > 0.0
                        and self._live_segment_async
                        and self._live_worker_thread is None):
                    self._live_evt.clear()
                    self._live_worker_thread = threading.Thread(
                        target=self._live_worker, daemon=True,
                        name=f"pose_live_{self._input_topic}")
                    self._live_worker_thread.start()
            # Without a topic there is nothing to subscribe to and no frames to
            # consume, so no worker; the node exists to own the publishers that
            # one-shot results go out on.
            self._running = True
            log.info(f"[pose] started: {self._input_topic or '(no topic, on-demand)'} "
                     f"→ {self._output_topic}")
            return self._status()

    def stop(self) -> dict:
        """Stop this node's worker. Does NOT touch the subscription.

        Destroying a subscription while the node is still registered with the
        executor races the executor's wait list and kills the spin thread with
        `InvalidHandle`, which takes every subscription in the process with it,
        silently. Teardown is dispose_node()'s job, after removal from the
        executor. Same order as vop and ocr.
        """
        # Flag first, lock second, so a start() holding the lock sees the flag
        # as soon as it releases rather than this call queueing behind it.
        self._stop_event.set()
        self._rgb_evt.set()
        self._live_evt.set()
        with self._lifecycle_lock:
            if self._worker and self._worker.is_alive():
                self._worker.join(timeout=3.0)
            self._worker = None
            if self._rgb_worker_thread and self._rgb_worker_thread.is_alive():
                self._rgb_worker_thread.join(timeout=2.0)
            self._rgb_worker_thread = None
            if self._live_worker_thread and self._live_worker_thread.is_alive():
                self._live_worker_thread.join(timeout=2.0)
            self._live_worker_thread = None
            with self._rgb_lock:
                self._rgb_job = None
                self._rgb_res = None
                self._rgb_last_scheduled = (-1, 0)
            self._running = False
            while True:
                try:
                    self._frame_queue.get_nowait()
                except queue.Empty:
                    break
            self._tracker.reset()
            self._idle_persons = []
            self._last_image_received_at = 0.0
            self._idle_finalized_at = 0.0
            self._last_pose_received_at = 0.0
            with self._recent_frames_lock:
                self._recent_frames.clear()
                self._recent_frames_bytes = 0
            if self._segment_buffer is not None:
                self._segment_buffer.reset()
                self._segment_preview = None
                self._last_segment_confirmed_at = 0.0
                self._last_segment_score = 0.0
            self._reset_live_segment_state()
            # Drop gesture state with the tracks it belongs to. Keeping it
            # would mean a restart inherits a held gesture and an armed
            # cooldown from before the stop, so the first real gesture after
            # a restart could be silently suppressed.
            if self._gesture_tracker is not None:
                self._gesture_tracker.reset()
            # Cached hand boxes belong to track ids that will not survive the
            # stop; keeping them would crop the next run at the previous run's
            # hand positions.
            if self._hand_channel is not None:
                self._hand_channel.reset()
            log.info(f"[pose] stopped: {self._input_topic or '(no topic)'}")
            return self._status()

    def _record_recent_frame(self, now: float, data) -> None:
        raw = bytes(data)
        with self._recent_frames_lock:
            if len(self._recent_frames) == self._recent_frames.maxlen:
                _, old = self._recent_frames.popleft()
                self._recent_frames_bytes -= len(old)
            self._recent_frames.append((now, raw))
            self._recent_frames_bytes += len(raw)
            cutoff = now - self._backfill_window_s
            while len(self._recent_frames) > 1 and (
                self._recent_frames[0][0] < cutoff
                or self._recent_frames_bytes > self._backfill_max_bytes
            ):
                _, old = self._recent_frames.popleft()
                self._recent_frames_bytes -= len(old)

    def _pick_backfill_frames(self, received_at: float) -> list:
        if (self._segment_buffer is None
                or self._activity_stall_backfill_s <= 0.0
                or self._last_pose_received_at <= 0.0
                or received_at - self._last_pose_received_at < self._activity_stall_backfill_s):
            return []
        if not callable(getattr(self._model, "infer_batch", None)):
            return []
        engine = getattr(self._model, "_engine", None)
        profiles = getattr(engine, "profiles", []) if engine is not None else []
        max_batch = max((shape[2][0] for shape in profiles), default=4) if profiles else 4
        max_bf = min(self._backfill_max_frames, max(0, int(max_batch) - 1))
        if max_bf <= 0:
            return []
        with self._recent_frames_lock:
            snap = list(self._recent_frames)
        if not snap:
            return []
        quiet_s = self._segment_buffer.quiet_s
        min_t = max(self._last_pose_received_at + 1e-6, received_at - self._backfill_window_s)
        cands = []
        next_t = received_at
        for t, data in reversed(snap):
            if t >= received_at - 1e-6:
                continue
            if next_t - t >= quiet_s:
                break
            next_t = t
            if t < min_t:
                break
            cands.append((t, data))
        cands.reverse()
        if not cands:
            return []
        if len(cands) <= max_bf:
            return cands
        sel = np.linspace(0, len(cands) - 1, max_bf + 2)[1:-1].round().astype(int)
        picks = []
        seen = set()
        for idx in sel:
            i = int(idx)
            if i not in seen:
                seen.add(i)
                picks.append(cands[i])
        return picks

    def _image_cb(self, msg: CompressedImage):
        if self._stop_event.is_set():
            return
        now = time.monotonic()
        self._last_image_received_at = now
        will_infer = (now - self._last_inference_time) >= self._frame_interval
        if self._segment_buffer is not None:
            # Pre-cropped ROI patches carry all RGB pixels needed for segment
            # classification; retain raw JPEG bytes only when hand_channel needs full BGR.
            keep_jpeg = will_infer and self._hand_channel is not None
            self._segment_buffer.append(msg.data if keep_jpeg else b"", now)
            if self._activity_stall_backfill_s > 0.0:
                self._record_recent_frame(now, msg.data)
        if not will_infer:
            return
        self._last_inference_time = now
        item = (now, msg.data) if self._segment_buffer is not None else msg.data
        # Drop the old frame if the queue is full (no backpressure).
        try:
            self._frame_queue.put_nowait(item)
        except queue.Full:
            try:
                dropped = self._frame_queue.get_nowait()
                if self._segment_buffer is not None and isinstance(dropped, tuple):
                    drop_payload = getattr(self._segment_buffer, "drop_payload", None)
                    if callable(drop_payload):
                        drop_payload(dropped[0])
            except queue.Empty:
                pass
            try:
                self._frame_queue.put_nowait(item)
            except queue.Full:
                pass

    def _next_worker_timeout(self) -> float:
        timeout = 0.1 if self._activity_idle_flush_s > 0.0 else 1.0
        if self._segment_buffer is not None:
            next_wait = getattr(self._segment_buffer, "next_wait_s", None)
            if callable(next_wait):
                previewed_t = (self._segment_preview[0][0]
                               if self._segment_preview is not None else None)
                wait_s = next_wait(time.monotonic(), self._activity_idle_flush_s, previewed_t)
                if wait_s is not None:
                    return max(.001, min(timeout, wait_s))
            elif (self._segment_preview is not None
                    and self._segment_preview[0][0] == self._last_image_received_at):
                remaining = (self._last_image_received_at + self._segment_buffer.quiet_s
                             - time.monotonic())
                return max(.001, min(timeout, remaining))
        if (self._segment_buffer is None
                and self._activity_idle_flush_s > 0.0 and self._idle_persons
                and self._last_image_received_at > self._idle_finalized_at):
            remaining = (self._last_image_received_at + self._activity_idle_flush_s
                         - time.monotonic())
            return max(.001, min(timeout, remaining))
        return timeout

    def _maybe_schedule_async_rgb(self) -> None:
        if not self._async_rgb_enabled or self._segment_buffer is None:
            return
        gen, posed = self._segment_buffer.snapshot_posed()
        obs_count = len(posed)
        if obs_count < self._rgb_first_obs:
            return
        # On continuous live streams longer than one sliding window, _live_worker
        # already evaluates the active window; skip redundant full-buffer RGB passes.
        if (self._live_segment_interval_s > 0.0 and obs_count >= 2
                and (posed[-1][0] - posed[0][0]) > max(self._live_segment_window_s + 1.0, 3.5)):
            return
        with self._rgb_lock:
            if self._rgb_job is not None:
                return
            last_gen, last_obs = self._rgb_last_scheduled
            if last_gen == gen and obs_count - last_obs < self._rgb_every_obs:
                return
            self._rgb_last_scheduled = (gen, obs_count)
            self._rgb_job = (gen, posed)
        self._rgb_evt.set()

    def _rgb_worker(self) -> None:
        while not self._stop_event.is_set():
            if not self._rgb_evt.wait(0.2):
                continue
            self._rgb_evt.clear()
            with self._rgb_lock:
                job = self._rgb_job
            if job is None:
                continue
            gen, posed = job
            try:
                if self._stop_event.is_set():
                    continue
                result = self._segment_backend.compute_rgb_probs(
                    posed, self._stop_event
                )
                if result is not None and not self._stop_event.is_set():
                    rgb_probs, obs_count = result
                    with self._rgb_lock:
                        prev = self._rgb_res
                        if prev is None or prev[0] < gen or (prev[0] == gen and obs_count >= prev[1]):
                            self._rgb_res = (gen, obs_count, rgb_probs)
            except Exception as error:
                log.warning(f"[pose] async rgb precompute failed: {error}")
            finally:
                with self._rgb_lock:
                    if self._rgb_job is job:
                        self._rgb_job = None

    def _get_usable_async_rgb(self, seg_gen, total_obs: int):
        if seg_gen is None or total_obs <= 0:
            return None
        with self._rgb_lock:
            res = self._rgb_res
        if res is None or res[0] != seg_gen:
            return None
        _, obs_count, rgb_probs = res
        if obs_count < self._rgb_cover_ratio * total_obs:
            return None
        return rgb_probs

    def _inference_worker(self):
        import cv2
        from plugins.pose_segment import make_dual_roi_patch
        from plugins.vision_runtime import decode_poses

        while not self._stop_event.is_set():
            try:
                item = self._frame_queue.get(timeout=self._next_worker_timeout())
            except queue.Empty:
                try:
                    self._flush_idle_activity()
                except Exception as error:
                    log.warning(f"[pose] idle action publication failed: {error}")
                continue
            started = time.time()
            try:
                if self._segment_buffer is not None:
                    received_at, jpeg_bytes = item
                else:
                    jpeg_bytes = item
                frame = cv2.imdecode(
                    np.frombuffer(jpeg_bytes, np.uint8), cv2.IMREAD_COLOR
                )
                if frame is None:
                    continue
                ctx_hw = (192 if getattr(self._segment_backend, "rgb_ctx_frames", 0) > 0
                          else 0)
                backfill_items = (self._pick_backfill_frames(received_at)
                                  if self._segment_buffer is not None else [])
                bf_decoded = []
                for bf_t, bf_jpeg in backfill_items:
                    bf_frame = cv2.imdecode(
                        np.frombuffer(bf_jpeg, np.uint8), cv2.IMREAD_COLOR
                    )
                    if bf_frame is not None:
                        bf_decoded.append((bf_t, bf_frame))
                if bf_decoded:
                    batch_frames = [bf_frame for _, bf_frame in bf_decoded] + [frame]
                    batch_results = []
                    cap = self._backfill_infer_batch_cap
                    for chunk_start in range(0, len(batch_frames), cap):
                        chunk = batch_frames[chunk_start:chunk_start + cap]
                        if len(chunk) == 1:
                            batch_results.append(self._model.infer(chunk[0]))
                        else:
                            batch_results.extend(self._model.infer_batch(chunk))
                        if self._stop_event.is_set():
                            break
                    if self._stop_event.is_set() or len(batch_results) != len(batch_frames):
                        break
                    for (bf_t, bf_frame), (bf_out, bf_meta) in zip(
                        bf_decoded, batch_results[:-1]
                    ):
                        bf_boxes, bf_scores, bf_kps = decode_poses(
                            bf_out, bf_meta, self._confidence
                        )
                        bf_patch = make_dual_roi_patch(
                            bf_frame, bf_boxes, bf_scores, bf_kps, ctx_hw=ctx_hw
                        )
                        self._segment_buffer.record_pose(
                            bf_t, bf_boxes, bf_scores, bf_kps, bf_frame.shape,
                            rgb_patch=bf_patch)
                    self._backfill_triggers += 1
                    self._backfill_frames += len(bf_decoded)
                    outputs, meta = batch_results[-1]
                else:
                    outputs, meta = self._model.infer(frame)
                    if self._stop_event.is_set():
                        break
                boxes, scores, keypoints = decode_poses(
                    outputs, meta, self._confidence
                )
                if self._segment_buffer is not None:
                    rgb_patch = make_dual_roi_patch(
                        frame, boxes, scores, keypoints, ctx_hw=ctx_hw
                    )
                    self._segment_buffer.record_pose(
                        received_at, boxes, scores, keypoints, frame.shape,
                        rgb_patch=rgb_patch)
                    self._last_pose_received_at = received_at
                    self._maybe_schedule_async_rgb()
                persons = self._describe(boxes, scores, keypoints, frame, started)
                if self._segment_backend is not None and self._segment_buffer is not None:
                    self._maybe_update_live_segment(received_at, persons)
                    self._apply_live_segment_activity(received_at, persons)
                self._publish(persons, frame, started)
                self._idle_persons = persons
                if self._segment_backend is not None:
                    self._flush_idle_activity()
            except Exception as e:
                log.error(f"[pose] inference error: {e}", exc_info=True)

    def _flush_idle_activity(self) -> None:
        """Finish one received segment; never create a new camera/detection frame."""
        if self._segment_backend is not None:
            self._flush_received_segment()
            return
        if (self._stop_event.is_set() or self._activity_idle_flush_s <= 0.0
                or not self._idle_persons):
            return
        received_at = self._last_image_received_at
        if (received_at <= self._idle_finalized_at or
                time.monotonic() - received_at < self._activity_idle_flush_s):
            return
        finalize = getattr(self._classifier, "finalize", None)
        self._idle_finalized_at = received_at
        if finalize is None:
            return
        started = time.time()
        persons = []
        updated = False
        for person in self._idle_persons:
            track = person["track"]
            if not track.history or started - track.last_seen > self._tracker.timeout_s:
                continue
            persons.append(person)
            try:
                result = finalize(list(track.history))
            except Exception as error:
                log.warning(f"[pose] idle action failed: {error}")
                continue
            activity = result.get("activity")
            if activity is None:
                continue
            stable, _ = track.activity_stabiliser.update(activity["name"])
            if stable != activity["name"]:
                continue
            verdict = {**person["verdict"], "activity": activity,
                       "evidence": {**(result.get("evidence") or {}),
                                    "finalized_after_idle_s": round(
                                        time.monotonic() - received_at, 3)}}
            persons[-1] = {**person, "verdict": verdict}
            updated = True
            track.activity = activity
            self._last_prediction = verdict["evidence"]
            self._last_actions[person["id"]] = activity["name"]
        if updated:
            # Keypoints and gestures have not received another image. Only the
            # lean action channel gets this last window's revised judgement.
            self._publish(persons, emit_gestures=False,
                          publish_skeleton=False, count_frame=False)

    def _flush_received_segment(self) -> None:
        if self._stop_event.is_set() or not self._frame_queue.empty():
            return
        now = time.monotonic()
        ready = self._segment_buffer.pop_ready(now)
        confirmed = ready is not None
        if not confirmed and self._activity_idle_flush_s < self._segment_buffer.quiet_s:
            ready = self._segment_buffer.snapshot_if_quiet(now, self._activity_idle_flush_s)
        if ready is None:
            return
        records, stats = ready
        received = [record for record in records if record[2] is not None]
        stats['processed_observations'] = len(received)
        key = (records[-1][0], len(received))
        if self._segment_preview is not None and self._segment_preview[0] == key:
            _, result, inference_ms = self._segment_preview
        else:
            started = time.perf_counter()
            precomputed_rgb = self._get_usable_async_rgb(
                stats.get("segment_gen"), len(received)
            )
            try:
                if getattr(self._segment_backend, "supports_precomputed_rgb", False):
                    result = self._segment_backend.recognize(
                        received, self._stop_event,
                        need_image=self._hand_channel is not None,
                        precomputed_rgb=precomputed_rgb)
                elif getattr(self._segment_backend, "supports_need_image", False):
                    result = self._segment_backend.recognize(
                        received, self._stop_event,
                        need_image=self._hand_channel is not None)
                else:
                    result = self._segment_backend.recognize(received, self._stop_event)
            except Exception as error:
                self._segment_backend.last_error = str(error)
                self._last_prediction = {**stats, "segment_error": str(error)}
                raise
            inference_ms = round((time.perf_counter()-started)*1000, 2)
            if not confirmed and self._frame_queue.empty():
                pop_same = getattr(self._segment_buffer, "pop_if_same_ready", None)
                if callable(pop_same):
                    same_ready = pop_same(time.monotonic(), key[0])
                    if same_ready is not None:
                        records, stats = same_ready
                        received = [record for record in records if record[2] is not None]
                        stats['processed_observations'] = len(received)
                        confirmed = True
        if not confirmed:
            self._segment_preview = (key, result, inference_ms)
            return
        if self._segment_preview is not None and self._segment_preview[0][0] <= key[0]:
            self._segment_preview = None
        seg_gen = stats.get("segment_gen")
        if seg_gen is not None:
            with self._rgb_lock:
                if self._rgb_res is not None and self._rgb_res[0] <= seg_gen:
                    self._rgb_res = None
        if result is None or self._stop_event.is_set():
            self._last_prediction = {**stats, "reason": "no segment decision"}
            return
        act = result.get("activity")
        score_val = float(act.get("score") or 0.0) if act is not None else 0.0
        if self._segment_count >= 1 and act is not None:
            within_bounce = (self._last_segment_confirmed_at > 0.0
                             and (now - self._last_segment_confirmed_at) < 2.5)
            weak_followup = (score_val < 0.38 if within_bounce
                             else (score_val < 0.35 and self._last_segment_score >= 0.55))
            if act.get("name") == "none" or weak_followup:
                self._last_prediction = {**result["evidence"], **stats,
                                         "inference_ms": inference_ms,
                                         "reason": "low-confidence follow-up fragment suppressed"}
                return
        self._last_segment_confirmed_at = now
        self._last_segment_score = score_val
        self._reset_live_segment_state()
        persons = self._describe(result["boxes"], result["scores"],
                                 result["keypoints"], result["image"], time.time(),
                                 primary_box=result["primary_box"])
        evidence = {**result["evidence"], **stats,
                    "inference_ms": inference_ms,
                    "dropped_segments": self._segment_buffer.dropped_segments}
        self._last_prediction = evidence
        self._segment_count += 1
        if persons:
            persons[0]["verdict"] = {**persons[0]["verdict"],
                                     "activity": result["activity"],
                                     "evidence": evidence}
        self._last_actions = {
            p["id"]: (p["verdict"].get("activity") or {}).get("name")
                     or p["verdict"].get("posture") or "unknown"
            for p in persons}
        self._publish(persons, emit_gestures=False,
                      publish_skeleton=False, count_frame=False)
        log.info(f"[pose] segment published: {act.get('name') if act else None} "
                 f"score={score_val:.3f} frames={stats.get('received_frames', 0)} "
                 f"obs={stats.get('processed_observations', 0)} "
                 f"bf={self._backfill_frames} ms={inference_ms}")

    def _clear_live_activity_locked(self) -> None:
        self._live_segment_activity = None
        self._live_segment_activity_at = 0.0
        self._live_segment_box = None
        self._live_segment_track_id = None

    def _clear_live_activity(self) -> None:
        with self._live_lock:
            self._clear_live_activity_locked()
            self._live_pending_action = None

    def _reset_live_segment_state(self) -> None:
        with self._live_lock:
            self._live_generation += 1
            self._live_job = None
            self._clear_live_activity_locked()
            self._live_pending_action = None
            self._last_live_segment_at = 0.0
            self._last_live_logged_name = None

    @staticmethod
    def _upper_body_visible_ratio(recent_posed: list, primary_box, min_conf: float) -> float:
        """Fraction of window frames where at least one shoulder of the target is visible."""
        pa = [float(v) for v in primary_box] if primary_box is not None else None
        area_a = (max(0.0, pa[2] - pa[0]) * max(0.0, pa[3] - pa[1])) if pa is not None else 0.0
        total = 0
        visible = 0
        for rec in recent_posed:
            pose_tuple = rec[2] if len(rec) > 2 else None
            if pose_tuple is None or len(pose_tuple) < 3:
                continue
            boxes, _scores, kps = pose_tuple[0], pose_tuple[1], pose_tuple[2]
            if kps is None or len(kps) == 0:
                continue
            idx = 0
            if pa is not None and boxes is not None and len(boxes) > 1:
                best_key = (-1.0, float("-inf"))
                for bi, pb in enumerate(boxes):
                    ix1 = max(pa[0], float(pb[0]))
                    iy1 = max(pa[1], float(pb[1]))
                    ix2 = min(pa[2], float(pb[2]))
                    iy2 = min(pa[3], float(pb[3]))
                    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
                    area_b = max(0.0, float(pb[2]) - float(pb[0])) * max(0.0, float(pb[3]) - float(pb[1]))
                    union = area_a + area_b - inter
                    iou = inter / union if union > 1e-6 else 0.0
                    l1 = sum(abs(float(pb[k]) - pa[k]) for k in range(4))
                    cand = (iou, -l1)
                    if cand > best_key:
                        best_key = cand
                        idx = bi
            kp = kps[idx]
            if len(kp) <= 6:
                continue
            total += 1
            if float(kp[5, 2]) >= min_conf or float(kp[6, 2]) >= min_conf:
                visible += 1
        return (visible / total) if total > 0 else 1.0

    @staticmethod
    def _select_live_person(persons: list, primary_box=None, track_id=None,
                            min_iou: Optional[float] = None):
        """Return the person dict matching `track_id` or `primary_box`."""
        if not persons:
            return None
        if track_id is not None:
            matched = next((p for p in persons if p.get("id") == track_id), None)
            if matched is not None or min_iou is None:
                return matched
        if primary_box is not None:
            candidates = [p for p in persons if p.get("track") is not None] or persons
            pa = [float(v) for v in primary_box]
            area_a = max(0.0, pa[2] - pa[0]) * max(0.0, pa[3] - pa[1])

            def _iou_and_l1(person):
                pb = person.get("box")
                if pb is None or len(pb) < 4:
                    return 0.0, float("inf")
                ix1 = max(pa[0], float(pb[0]))
                iy1 = max(pa[1], float(pb[1]))
                ix2 = min(pa[2], float(pb[2]))
                iy2 = min(pa[3], float(pb[3]))
                inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
                area_b = max(0.0, float(pb[2]) - float(pb[0])) * max(0.0, float(pb[3]) - float(pb[1]))
                union = area_a + area_b - inter
                iou = inter / union if union > 1e-6 else 0.0
                l1 = sum(abs(float(pb[i]) - pa[i]) for i in range(4))
                return iou, l1

            scored = [(idx, *_iou_and_l1(p), p) for idx, p in enumerate(candidates)]
            best_iou = max(item[1] for item in scored)
            if min_iou is not None:
                if best_iou < float(min_iou):
                    return None
                return max(scored, key=lambda item: (item[1], -item[2], -item[0]))[3]
            if best_iou > 0.05:
                return max(scored, key=lambda item: (item[1], -item[2], -item[0]))[3]
            return min(scored, key=lambda item: (item[2], item[0]))[3]
        if min_iou is not None:
            return None
        return persons[0]

    def _live_worker(self) -> None:
        """Run continuous sliding-window recognition off the main pose thread."""
        while not self._stop_event.is_set():
            if not self._live_evt.wait(0.2):
                continue
            self._live_evt.clear()
            with self._live_lock:
                job = self._live_job
            if job is None:
                continue
            try:
                self._run_live_segment_job(job)
            except Exception as error:  # noqa: BLE001 — never kill the background thread
                log.warning(f"[pose] live worker error: {error}")
            finally:
                with self._live_lock:
                    if self._live_job is job:
                        self._live_job = None

    def _run_live_segment_job(self, job: tuple) -> None:
        job_gen, now_mono, recent_posed, span_s, person_refs = job
        if self._stop_event.is_set():
            return
        t0 = time.perf_counter()
        recognize_kwargs = {}
        if getattr(self._segment_backend, "supports_need_image", False):
            recognize_kwargs["need_image"] = False
        if getattr(self._segment_backend, "supports_neutralize_low_fps", False):
            recognize_kwargs["neutralize_low_fps"] = True
        try:
            result = self._segment_backend.recognize(
                recent_posed, self._stop_event, **recognize_kwargs)
        except Exception as error:
            self._segment_backend.last_error = str(error)
            with self._live_lock:
                if job_gen == self._live_generation and not self._stop_event.is_set():
                    self._last_prediction = {
                        "source": "live-sliding-window",
                        "window_s": round(span_s, 3),
                        "observations": len(recent_posed),
                        "segment_error": str(error),
                    }
            log.warning(f"[pose] live sliding-window segment failed: {error}")
            return
        inference_ms = round((time.perf_counter() - t0) * 1000, 2)
        if self._stop_event.is_set():
            return

        base_pred = {
            "source": "live-sliding-window",
            "window_s": round(span_s, 3),
            "observations": len(recent_posed),
            "inference_ms": inference_ms,
        }
        if result is None:
            with self._live_lock:
                if job_gen == self._live_generation and not self._stop_event.is_set():
                    self._last_prediction = {**base_pred, "reason": "no live decision"}
            return

        evidence = dict(result.get("evidence") or {})
        action_id = evidence.get("best_action_id")
        if action_id is not None:
            from plugins.pose_segment import OFFICIAL_126_CLASSES
            labels = OFFICIAL_126_CLASSES.get(int(action_id))
            if labels is not None:
                base_pred["best_action_zh"], base_pred["best_action"] = labels

        primary_box = result.get("primary_box")
        upper_ratio = self._upper_body_visible_ratio(
            recent_posed, primary_box, self._kpt_confidence)
        base_pred["upper_body_visible_ratio"] = round(upper_ratio, 3)

        act = result.get("activity")
        score_val = float(act.get("score") or 0.0) if act is not None else 0.0
        act_id = (act.get("action_id") if act is not None else None)
        if act_id is None and act is not None:
            act_id = act.get("name")

        with self._live_lock:
            if self._stop_event.is_set() or job_gen != self._live_generation:
                return
            if act is None or act.get("name") == "none":
                self._clear_live_activity_locked()
                self._live_pending_action = None
                self._last_prediction = {**evidence, **base_pred}
                if self._last_live_logged_name is not None:
                    log.info(f"[pose] live segment cleared (was {self._last_live_logged_name})")
                    self._last_live_logged_name = None
                return

            raw_act_id = act.get("action_id")
            try:
                is_household = (
                    raw_act_id is not None
                    and int(raw_act_id) in self._LIVE_HOUSEHOLD_ACTION_IDS
                )
            except (TypeError, ValueError):
                is_household = False

            if is_household and upper_ratio < self._live_segment_upper_min_ratio:
                self._clear_live_activity_locked()
                self._live_pending_action = None
                self._last_prediction = {
                    **evidence, **base_pred,
                    "reason": "live cropped upper-body household suppressed",
                }
                return

            eff_min_score = (
                self._live_segment_hh_min_score
                if is_household
                else self._live_segment_min_score
            )
            eff_direct_score = (
                self._live_segment_hh_direct_score
                if is_household
                else self._live_segment_direct_score
            )
            eff_confirm_windows = (
                self._live_segment_hh_confirm_windows
                if is_household
                else self._live_segment_confirm_windows
            )

            if score_val < eff_min_score:
                self._clear_live_activity_locked()
                self._live_pending_action = None
                self._last_prediction = {
                    **evidence, **base_pred,
                    "reason": "live score below threshold",
                }
                return

            if (upper_ratio < self._live_segment_upper_min_ratio
                    and score_val < eff_direct_score):
                self._clear_live_activity_locked()
                self._live_pending_action = None
                self._last_prediction = {
                    **evidence, **base_pred,
                    "reason": "live cropped upper-body score below threshold",
                }
                return

            if score_val < eff_direct_score and eff_confirm_windows > 1:
                prev_id, prev_cnt = (
                    self._live_pending_action
                    if self._live_pending_action is not None
                    else (None, 0)
                )
                count = (prev_cnt + 1) if prev_id == act_id else 1
                self._live_pending_action = (act_id, count)
                if count < eff_confirm_windows:
                    self._last_prediction = {
                        **evidence, **base_pred,
                        "reason": "awaiting live confirmation",
                    }
                    return
            else:
                self._live_pending_action = (act_id, eff_confirm_windows)

            self._last_prediction = {**evidence, **base_pred}
            live_act = {**act, "source": "segment-live"}
            target = self._select_live_person(person_refs, primary_box=primary_box)
            self._live_segment_activity = live_act
            self._live_segment_activity_at = now_mono
            box_src = primary_box
            if box_src is None or len(box_src) < 4:
                box_src = target.get("box") if target is not None else None
            self._live_segment_box = (
                [float(v) for v in box_src[:4]]
                if box_src is not None and len(box_src) >= 4
                else None
            )
            self._live_segment_track_id = target["id"] if target is not None else None
            self._live_segment_count += 1
            if live_act["name"] != self._last_live_logged_name:
                self._last_live_logged_name = live_act["name"]
                log.info(f"[pose] live segment: {live_act['name']} "
                         f"score={score_val:.3f} upper={upper_ratio:.2f} "
                         f"obs={len(recent_posed)} window={span_s:.2f}s ms={inference_ms}")
            else:
                log.debug(f"[pose] live segment: {live_act['name']} "
                          f"score={score_val:.3f} ms={inference_ms}")

    def _maybe_update_live_segment(self, now_mono: float, persons: list) -> None:
        """Schedule or run periodic sliding-window recognition on continuous streams."""
        if (self._segment_backend is None or self._segment_buffer is None
                or self._live_segment_interval_s <= 0.0
                or self._stop_event.is_set() or not persons):
            return
        with self._live_lock:
            if (self._last_live_segment_at > 0.0
                    and (now_mono - self._last_live_segment_at) < self._live_segment_interval_s):
                return
            async_active = (
                self._live_worker_thread is not None
                and self._live_worker_thread.is_alive()
            )
            if async_active and self._live_job is not None:
                return
            job_gen = self._live_generation

        snap_recent = getattr(self._segment_buffer, "snapshot_recent_posed", None)
        if callable(snap_recent):
            _, recent_posed, span_s = snap_recent(now_mono, self._live_segment_window_s)
        else:
            cutoff = float(now_mono) - float(self._live_segment_window_s)
            _, posed = self._segment_buffer.snapshot_posed()
            recent_posed = [r for r in posed if r[0] >= cutoff]
            span_s = (recent_posed[-1][0] - recent_posed[0][0]) if len(recent_posed) >= 2 else 0.0
        if len(recent_posed) < self._live_segment_min_obs or span_s < self._live_segment_min_span_s:
            return

        person_refs = [
            {
                "id": p.get("id"),
                "box": list(p["box"]) if p.get("box") is not None else None,
                "track": p.get("track"),
            }
            for p in persons
        ]
        job = (job_gen, now_mono, recent_posed, span_s, person_refs)
        if async_active:
            with self._live_lock:
                if self._live_job is not None or job_gen != self._live_generation:
                    return
                self._last_live_segment_at = now_mono
                self._live_job = job
            self._live_evt.set()
            return
        with self._live_lock:
            self._last_live_segment_at = now_mono
        self._run_live_segment_job(job)

    def _apply_live_segment_activity(self, now_mono: float, persons: list) -> None:
        """Attach non-expired sliding-window activity to its tracked person."""
        if not persons:
            return
        with self._live_lock:
            live_act = self._live_segment_activity
            if live_act is None:
                return
            if (now_mono - self._live_segment_activity_at) > self._live_segment_ttl_s:
                self._clear_live_activity_locked()
                self._live_pending_action = None
                return
            track_id = self._live_segment_track_id
            live_box = self._live_segment_box
            last_pred = dict(self._last_prediction)
        rebound = False
        if track_id is not None:
            target = self._select_live_person(persons, track_id=track_id)
            if target is None and live_box is not None:
                target = self._select_live_person(
                    persons, primary_box=live_box,
                    min_iou=self._live_segment_rebind_min_iou,
                )
                rebound = target is not None
        elif live_box is not None:
            target = self._select_live_person(
                persons, primary_box=live_box,
                min_iou=self._live_segment_rebind_min_iou,
            )
            rebound = target is not None
        else:
            target = self._select_live_person(persons)
        if target is None:
            return
        target_box = target.get("box")
        has_valid_box = target_box is not None and len(target_box) >= 4
        if rebound or has_valid_box:
            with self._live_lock:
                if (self._live_segment_activity is live_act
                        and self._live_segment_track_id == track_id):
                    if rebound:
                        self._live_segment_track_id = target.get("id")
                    if has_valid_box:
                        self._live_segment_box = [float(v) for v in target_box[:4]]
        target["verdict"] = {
            **target["verdict"],
            "activity": live_act,
            "evidence": {
                **(target["verdict"].get("evidence") or {}),
                **last_pred,
            },
        }
        if target.get("track") is not None:
            target["track"].activity = live_act
        self._last_actions[target["id"]] = live_act["name"]

    # ── payload construction ─────────────────────────────────────────────

    def _describe(self, boxes, scores, keypoints, frame, now_wall: float,
                  primary_box=None) -> list:
        """Associate, classify, and build one record per person.

        The tracker is fed in confidence order and capped at `max_persons`, so
        the people dropped on a crowded frame are the least certain ones rather
        than whichever happened to be decoded first.
        """
        order = np.argsort(np.asarray(scores, dtype=np.float32))[::-1]
        if primary_box is not None and len(order):
            primary = int(np.abs(np.asarray(boxes)-primary_box).sum(axis=1).argmin())
            order = np.array([primary]+[int(i) for i in order if i != primary])
        order = order[:self._max_persons]
        boxes = [boxes[i] for i in order]
        kept_scores = [float(scores[i]) for i in order]
        kept_keypoints = [keypoints[i] for i in order]

        height, width = frame.shape[:2] if hasattr(frame, "shape") else (0, 0)
        # The tracker's clock is the frame's, not the wall's: every temporal
        # threshold in pose_action is in seconds of video. The frame size goes
        # with it because a learned backend normalises the skeleton by the
        # frame, and cannot derive that from the keypoints.
        tracks = self._tracker.update(boxes, kept_keypoints, now_wall,
                                      image_size=(width, height))
        half_w, half_h = max(width / 2.0, 1.0), max(height / 2.0, 1.0)

        persons = []
        for track, box, score, kpts in zip(tracks, boxes, kept_scores,
                                           kept_keypoints):
            # The learned backend is throttled, the geometry is not. Its
            # window is 2.5 s, so two runs one frame apart share 97% of their
            # input and cost 20 ms each; measured on Orin 6 with three people,
            # re-running it every frame put the card at 98.9 ms per frame —
            # a 10 fps ceiling on a 12 fps stream. The geometry beside it costs
            # 0.68 ms and does run every frame, so posture stays frame-rate.
            #
            # Staggered by track id so two people do not both pay on the same
            # frame, which would show up as a periodic stutter rather than as a
            # higher average.
            due = (now_wall - track.activity_t) >= self._activity_interval_s
            if self._activity_interval_s > 0 and not due:
                stagger = (track.id % 3) * self._activity_interval_s / 3.0
                due = (now_wall - track.activity_t) >= (
                    self._activity_interval_s + stagger)
            if self._segment_backend is not None:
                due = False
            verdict = dict(self._classifier.classify(
                list(track.history), want_activity=due))
            if due:
                track.activity = verdict.get("activity")
                track.activity_t = now_wall
                self._last_prediction = verdict.get("evidence") or {}
            elif self._segment_backend is None and track.activity is not None:
                verdict["activity"] = track.activity
            if self._segment_backend is not None:
                verdict["activity"] = None
            # Hysteresis, per person, per channel. Every threshold here is a
            # cliff and at the boundaries the raw answer flips on every frame —
            # a label alternating twelve times a second is worse than a stable
            # wrong one, because nothing downstream can act on it. The two
            # channels are stabilised independently: a posture settling must not
            # hold back an activity, or vice versa.
            posture, pending = track.posture_stabiliser.update(
                verdict.get("posture") or "unknown")
            if posture != (verdict.get("posture") or "unknown"):
                verdict["evidence"] = {**(verdict.get("evidence") or {}),
                                       "raw_posture": verdict.get("posture")}
                verdict["posture"] = None if posture == "unknown" else posture
                verdict["posture_confidence"] = 0.0
            if pending:
                verdict["evidence"] = {**(verdict.get("evidence") or {}),
                                       "pending_posture": pending}

            activity = verdict.get("activity")
            name, _ = track.activity_stabiliser.update(
                activity["name"] if activity else "__absent__")
            if activity and name != activity["name"]:
                verdict["evidence"] = {**(verdict.get("evidence") or {}),
                                       "raw_activity": activity["name"]}
                verdict["activity"] = None
            elif not activity and name != "__absent__":
                # The stabiliser is still holding the previous activity; do not
                # resurrect it with a stale score, just say nothing this frame.
                pass

            cx = (float(box[0]) + float(box[2])) / 2.0
            cy = (float(box[1]) + float(box[3])) / 2.0
            persons.append({
                "track": track,
                "id": track.id,
                "score": round(score, 2),
                "box": [float(v) for v in box],
                "keypoints": kpts,
                "position": [round((cx - half_w) / half_w, 3),
                             round((cy - half_h) / half_h, 3)],
                "verdict": verdict,
            })
        # Hands last, and over the whole frame rather than inside the loop:
        # the channel spends its budget on the largest hands in frame, which it
        # cannot decide one person at a time.
        if self._hand_channel is not None:
            try:
                self._hand_channel.update(persons, frame, now_wall)
            except Exception as error:  # noqa: BLE001 — never lose the bodies
                log.warning(f"[pose] hand channel failed: {error}")

        if self._hand_channel is not None and self._hand_gestures:
            for person in persons:
                name_hand_shapes(person, self._hand_gestures)

        self._last_actions = {
            p["id"]: (p["verdict"].get("activity") or {}).get("name")
                     or p["verdict"].get("posture") or "unknown"
            for p in persons
        }
        return persons

    def _lean_record(self, person: dict) -> dict:
        """Two channels, because two different questions are answered.

        `posture` is the shape the body is in — a state, readable from one
        frame, and everybody has one. `activity` is what they are doing — a
        process, needs motion, and may legitimately be absent. Neither is
        derived from the other and there is no third field flattening them: a
        single `action` picked by priority across both put `standing` and
        `reading` in one slot whose vocabulary was the union of everything, and
        a consumer could not rely on it coming from a known set.
        """
        verdict = person["verdict"]
        record = {
            "id": person["id"],
            "position": person["position"],
            "posture": verdict.get("posture"),
            "posture_confidence": verdict.get("posture_confidence", 0.0),
        }
        activity = verdict.get("activity")
        if activity:
            record["activity"] = activity["name"]
            record["activity_zh"] = activity["name_zh"]
            record["activity_score"] = activity["score"]
        if verdict.get("point_direction"):
            record["point_direction"] = verdict["point_direction"]
        # Evidence rides along only for the one activity a robot acts on:
        # "they fell" without the numbers behind it is not something an operator
        # can check.
        if activity and activity["name"] == "falling down":
            record["evidence"] = verdict.get("evidence", {})
        if self._publish_bbox:
            record["bbox"] = [round(v, 1) for v in person["box"]]
        if self._publish_keypoints == "compact":
            record["keypoints"] = _compact_keypoints(person["keypoints"])
        elif self._publish_keypoints == "full":
            record["keypoints"] = _full_keypoints(person["keypoints"])
        if self._hand_channel is not None:
            hands = person.get("hands") or {}
            # *Which* hands were resolvable is cheap and is the part a text
            # model can act on; the 42 coordinates are not, and ride on the
            # skeleton topic instead.
            record["hands_seen"] = sorted(side for side, value in hands.items()
                                          if value is not None)
            named = {side: name for side, name
                     in (person.get("hand_gestures") or {}).items() if name}
            if named:
                record["hand_gestures"] = named
            if self._publish_hand_keypoints != "off":
                detail = (_compact_keypoints
                          if self._publish_hand_keypoints == "compact"
                          else _full_keypoints)
                record["hand_keypoints"] = {
                    side: detail(value) for side, value in hands.items()
                    if value is not None}
        return record

    def _skeleton_record(self, person: dict) -> dict:
        verdict = person["verdict"]
        return {
            "id": person["id"],
            "score": person["score"],
            "bbox": [round(v, 1) for v in person["box"]],
            "posture": verdict.get("posture"),
            "activity": (verdict["activity"]["name"]
                         if verdict.get("activity") else None),
            "keypoints": _full_keypoints(self._payload_keypoints(person)),
        }

    def _payload_keypoints(self, person: dict):
        """Body keypoints, with both hands appended when the channel is on.

        Appended and never interleaved: pose2d.js keeps its own copy of the
        COCO bone table and any already-wired consumer indexes the first 17.
        See hand_runtime.merge_keypoints.
        """
        if self._hand_channel is None:
            return person["keypoints"]
        hands = person.get("hands") or {}
        return merge_keypoints(person["keypoints"], hands.get("left"),
                               hands.get("right"))

    def publish_persons(self, persons: list, frame=None,
                        started: Optional[float] = None) -> None:
        """Publish one frame's worth of results from a one-shot photo action.

        Gesture transitions are deliberately NOT emitted here. Every threshold
        in the gesture tracker is a duration over consecutive frames, and a
        photo is one frame with made-up track ids — feeding it in would either
        emit nothing (and pollute the tracker's state with ids that belong to
        no track) or, with a zero dwell configured, announce a gesture from a
        still image that cannot support one.
        """
        self._publish(persons, frame, started, emit_gestures=False)

    def _publish(self, persons: list, frame=None,
                 started: Optional[float] = None, *,
                 emit_gestures: bool = True,
                 publish_skeleton: bool = True,
                 count_frame: bool = True) -> None:
        if count_frame:
            self._detect_count += 1
        self._person_count = len(persons)
        payload = {
            "timestamp": time.time(),
            "count": len(persons),
            "persons": [self._lean_record(p) for p in persons],
        }
        if started is not None:
            # Measured from the start of processing this frame, not its arrival:
            # queue wait is a function of the fps cap, not of how long inference
            # takes, and mixing them makes the number unreadable. Same as vop.
            payload["latency_ms"] = int((time.time() - started) * 1000)
        message = String()
        message.data = json.dumps(payload, ensure_ascii=False)
        self._pub.publish(message)

        sub_count_fn = getattr(self._pub_skeleton, "get_subscription_count", None)
        if publish_skeleton and (sub_count_fn is None or sub_count_fn() > 0):
            height, width = ((frame.shape[0], frame.shape[1])
                             if frame is not None and hasattr(frame, "shape")
                             else (0, 0))
            skeleton = {
                "timestamp": payload["timestamp"],
                "count": len(persons),
                # The renderer has no other way to know what the coordinates are
                # relative to — keypoints are in source-frame pixels.
                "image_size": [int(width), int(height)],
                # The payload describes its own layout, which is what lets the
                # renderer draw 59 keypoints with no frontend change at all —
                # pose2d.js already prefers a payload-carried table over its copy.
                "keypoint_names": (merged_keypoint_names(COCO_KEYPOINTS)
                                   if self._hand_channel is not None
                                   else list(COCO_KEYPOINTS)),
                "skeleton": (merged_skeleton(COCO_SKELETON, N_KEYPOINTS)
                             if self._hand_channel is not None
                             else [list(edge) for edge in COCO_SKELETON]),
                "persons": [self._skeleton_record(p) for p in persons],
            }
            skeleton_message = String()
            skeleton_message.data = json.dumps(skeleton, ensure_ascii=False)
            self._pub_skeleton.publish(skeleton_message)

        if emit_gestures:
            self._publish_gesture_events_for(persons, payload["timestamp"])

        if self._pub_overlay is not None and frame is not None:
            self._publish_overlay_frame(persons, frame)

    def _publish_gesture_events_for(self, persons: list, now: float) -> None:
        """Emit whatever transitions this frame caused, if anything.

        The tracker is advanced even when there is no publisher, so that
        turning the topic on mid-run does not inherit a stale state machine
        that believes a gesture from minutes ago is still being held.
        """
        if self._gesture_tracker is None:
            return
        try:
            events = self._gesture_tracker.update(persons, now)
        except Exception as error:  # noqa: BLE001 — never lose the real result
            log.warning(f"[pose] gesture tracking failed: {error}")
            return
        for event in events:
            self._gesture_count += 1
            self._recent_gestures.append(event)
            if self._pub_gesture is None:
                continue
            message = String()
            message.data = json.dumps(event, ensure_ascii=False)
            self._pub_gesture.publish(message)
            log.info("[pose] gesture %s: %s track=%s",
                     event.get("event"), event.get("gesture"),
                     event.get("track"))
        del self._recent_gestures[:-10]

    def _publish_overlay_frame(self, persons: list, frame) -> None:
        try:
            import cv2

            canvas = frame.copy()
            draw_skeleton(canvas, persons, self._kpt_confidence,
                          with_hands=self._hand_channel is not None)
            ok, buffer = cv2.imencode(".jpg", canvas,
                                      [int(cv2.IMWRITE_JPEG_QUALITY), 80])
            if not ok:
                return
            message = CompressedImage()
            message.header.stamp = self.get_clock().now().to_msg()
            message.format = "jpeg"
            message.data = buffer.tobytes()
            self._pub_overlay.publish(message)
        except Exception as error:  # noqa: BLE001 — never lose the real result
            log.warning(f"[pose] overlay publish failed: {error}")


# Colour per track id, so two people keep two colours between frames. BGR,
# because this is drawn with cv2.
_TRACK_COLOURS = (
    (255, 176, 77), (119, 215, 125), (120, 120, 240), (220, 190, 110),
    (200, 130, 220), (110, 210, 220),
)
_ALERT_COLOUR = (87, 119, 215)      # var(--orange) in BGR

#: Labels drawn in the alert colour. Same set the web renderer uses, and the
#: same reason: somebody on the floor is worth looking at whether or not
#: anything called it a fall.
_ALERT_LABELS = ("falling down", "lying")


def is_alerting(verdict: dict) -> bool:
    """Is this person on the ground?

    Decided from the channels, never from `overlay_label`'s output: that is a
    compound string once both channels are present ("lying | falling down"), so
    testing it for membership in a label set silently stops matching.
    """
    activity = verdict.get("activity")
    if isinstance(activity, dict):
        activity = activity.get("name")
    return verdict.get("posture") in _ALERT_LABELS or activity in _ALERT_LABELS


def overlay_label(verdict: dict, hand_gestures: Optional[dict] = None) -> str:
    """The one line drawn over a person.

    Both channels when both are there — `upright | hand waving` — because they
    answer different questions and showing only one hides the other. Posture
    first: it is the thing that is always available, so the label does not
    change shape when an activity comes and goes.

    This read `verdict["action"]` until that field was removed, and then
    silently labelled everybody `unknown`: the drawing tests passed because they
    fed a hand-built verdict that still had the old key, which is exactly how a
    renderer keeps drawing after its data has moved.
    """
    activity = verdict.get("activity")
    if isinstance(activity, dict):
        activity = activity.get("name")
    posture = verdict.get("posture")
    parts = [p for p in (posture, activity) if p]
    # The hand shape goes on the end rather than replacing anything: it is a
    # third channel, not a better answer to the same question. Which hand is
    # named because an overlay is looked at to check a judgement, and "ok" on
    # the wrong hand is the kind of thing only the side makes visible.
    for side in ("left", "right"):
        name = (hand_gestures or {}).get(side)
        if name:
            parts.append(f"{side[0]}:{name}")
    # ASCII only. cv2.putText draws with a Hershey font, which has no glyph
    # for anything outside ASCII — the middle dot this used to join on came
    # out as "??" in every overlay that had both a posture and an activity,
    # and had done since the separator was introduced. Nothing logged it,
    # because nothing was wrong anywhere except on the picture.
    return " | ".join(parts) if parts else "unknown"


def draw_skeleton(canvas, persons: list, kpt_confidence: float,
                  skeleton=None, with_hands: bool = False) -> None:
    """Draw bones, joints and the action label onto a BGR frame, in place.

    A joint below `kpt_confidence` is skipped rather than drawn: the engine
    emits a coordinate for every joint whether it saw it or not, so drawing
    them all puts a limb through whatever (0, 0) happens to be. That gate is
    also what lets a hand that was not read be *appended* as zeros rather than
    omitted — it simply does not draw.

    `with_hands` makes this draw the 59-joint skeleton instead of the body's
    17, using the same merged bone table the dashboard renderer is handed. The
    overlay had to be told separately because it builds its picture here
    rather than from the published payload, so it kept drawing 17 joints long
    after the topic carried 59.
    """
    import cv2

    if skeleton is None:
        skeleton = (merged_skeleton(COCO_SKELETON, N_KEYPOINTS) if with_hands
                    else COCO_SKELETON)
    for person in persons:
        points = person["keypoints"]
        if with_hands:
            hands = person.get("hands") or {}
            points = merge_keypoints(points, hands.get("left"),
                                     hands.get("right"))
        keypoints = np.asarray(points, dtype=np.float32)
        verdict = person.get("verdict") or {}
        label = overlay_label(verdict, person.get("hand_gestures"))
        colour = (_ALERT_COLOUR if is_alerting(verdict)
                  else _TRACK_COLOURS[int(person.get("id", 0)) % len(_TRACK_COLOURS)])
        visible = keypoints[:, 2] >= kpt_confidence
        for a, b in skeleton:
            if a < len(visible) and b < len(visible) and visible[a] and visible[b]:
                cv2.line(canvas,
                         (int(keypoints[a, 0]), int(keypoints[a, 1])),
                         (int(keypoints[b, 0]), int(keypoints[b, 1])),
                         colour, 2, cv2.LINE_AA)
        for index in range(len(visible)):
            if not visible[index]:
                continue
            # Hand joints are drawn smaller: there are 21 of them inside a
            # span the body uses two or three for, and at body-joint size they
            # merge into one blob exactly where the detail is.
            radius = 3 if index < N_KEYPOINTS else 2
            cv2.circle(canvas, (int(keypoints[index, 0]),
                                int(keypoints[index, 1])), radius, colour, -1,
                       cv2.LINE_AA)
        box = person.get("box") or person.get("bbox")
        if box:
            cv2.putText(canvas, f"#{person.get('id', '?')} {label}",
                        (int(box[0]), max(int(box[1]) - 6, 12)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, colour, 1, cv2.LINE_AA)


def name_hand_shapes(person: dict, allowed) -> dict:
    """Name the shape of each of a person's hands, in place.

    A free function because both paths need it and only one of them is a
    streaming node: the photo actions were left out of the keypoint wiring
    once already, and a card that reports 21 joints with no name while
    `hands: gesture` is set looks broken rather than unimplemented.
    """
    shapes, evidence = {}, {}
    for side, points in (person.get("hands") or {}).items():
        if points is None:
            continue
        verdict = classify_hand(points, allowed=allowed)
        shapes[side] = verdict.get("gesture")
        if verdict.get("gesture"):
            evidence[side] = verdict.get("evidence")
        if verdict.get("point_direction"):
            # The finger beats the forearm at saying where somebody is
            # pointing, so it replaces the body channel's guess rather than
            # sitting beside it.
            verdict_out = person.setdefault("verdict", {})
            verdict_out["point_direction"] = verdict["point_direction"]
            verdict_out["point_vector"] = verdict.get("point_vector")
    if shapes:
        person["hand_gestures"] = shapes
        person["hand_gesture_evidence"] = evidence
    return shapes


# ── Plugin class ──────────────────────────────────────────────────────────────

# Config keys that belong to the action rules rather than to the detector.
_THRESHOLD_KEYS = ("kpt_confidence", "fall_drop_ratio", "fall_drop_window_s",
                   "fall_settle_s")


class PosePerceptionPlugin:
    PREFIX = "pose"

    def __init__(self, plugin_cfg: dict, namespace: str, executor):
        self._namespace = namespace
        self._executor = executor
        # Kept whole for the image-source helpers, which read image_roots and
        # max_image_bytes straight from it (plugins/image_input.py).
        self._plugin_cfg = dict(plugin_cfg or {})
        self._confidence = float(plugin_cfg.get("confidence", 0.4))
        self._fps = int(plugin_cfg.get("fps", 12))
        self._max_fps = int(plugin_cfg.get("max_fps") or 0)
        self._kpt_confidence = float(
            plugin_cfg.get("kpt_confidence", DEFAULT_THRESHOLDS["kpt_confidence"]))
        self._max_persons = int(plugin_cfg.get("max_persons", 5))
        self._publish_keypoints = _keypoint_level(plugin_cfg.get("publish_keypoints"))
        self._publish_bbox = bool(plugin_cfg.get("publish_bbox", True))
        self._publish_overlay = bool(plugin_cfg.get("publish_overlay", False))
        self._publish_gesture_events = bool(
            plugin_cfg.get("publish_gesture_events", True))
        self._gesture_whitelist = _gesture_whitelist(
            plugin_cfg.get("gesture_whitelist"))
        self._gesture_hold_s = float(plugin_cfg.get("gesture_hold_s",
                                                    DEFAULT_HOLD_S))
        self._gesture_release_s = float(plugin_cfg.get("gesture_release_s",
                                                       DEFAULT_RELEASE_S))
        self._gesture_cooldown_s = float(plugin_cfg.get("gesture_cooldown_s",
                                                        DEFAULT_COOLDOWN_S))
        self._gesture_min_score = float(plugin_cfg.get("gesture_min_score", 0.0))
        self._hands = _hands_enabled(plugin_cfg.get("hands"))
        self._hand_interval_s = float(plugin_cfg.get("hand_interval_s", 0.25))
        self._hand_max_rois = int(plugin_cfg.get("hand_max_rois", 2))
        self._hand_min_forearm_px = float(
            plugin_cfg.get("hand_min_forearm_px", DEFAULT_MIN_FOREARM_PX))
        self._hand_hold_s = float(plugin_cfg.get("hand_hold_s",
                                                 DEFAULT_HAND_HOLD_S))
        self._hand_confidence = float(plugin_cfg.get("hand_confidence",
                                                     DEFAULT_HAND_CONFIDENCE))
        self._publish_hand_keypoints = _keypoint_level(
            plugin_cfg.get("publish_hand_keypoints"))
        self._action_window_s = float(plugin_cfg.get("action_window_s", 1.5))
        self._backend_migrated: Optional[str] = None
        self._action_backend = self._migrate_backend(
            str(plugin_cfg.get("action_backend", "hybrid")))
        self._action_min_score = float(
            plugin_cfg.get("action_min_score", DEFAULT_MIN_SCORE))
        self._prenorm_mode = str(plugin_cfg.get("prenorm_mode", PRENORM_MODE))
        self._min_motion = float(plugin_cfg.get("min_motion", MIN_MOTION))
        self._action_modality = str(plugin_cfg.get("action_modality", "auto"))
        self._strict_vocabulary = (
            bool(plugin_cfg["strict_vocabulary"])
            if "strict_vocabulary" in plugin_cfg and plugin_cfg["strict_vocabulary"] is not None
            else None
        )
        self._tracker_timeout_s = float(plugin_cfg.get("tracker_timeout_s", 1.0))
        self._label_hold = int(plugin_cfg.get("label_hold", 3))
        self._activity_interval_s = float(
            plugin_cfg.get("activity_interval_s", 0.35))
        self._activity_idle_flush_s = max(0.0, float(
            plugin_cfg.get("activity_idle_flush_s") or 0.0))
        self._activity_segment_pause_s = max(0.0, float(
            plugin_cfg.get("activity_segment_pause_s") or 0.0))
        self._activity_stall_backfill_s = max(0.0, float(
            plugin_cfg.get("activity_stall_backfill_s") or 0.0))
        self._activity_mode = str(os.environ.get("POSE_ACTIVITY_MODE") or
                                  plugin_cfg.get("activity_mode", "rolling"))
        self._window_maturity_s = float(
            plugin_cfg.get("window_maturity_s", 0.0))
        self._min_window_frames = int(
            plugin_cfg.get("min_window_frames", 1))
        # Why a temporal backend may be unavailable, kept so `info` can say it
        # instead of the card looking like it chose the geometry on purpose.
        self._backend_fallback: Optional[str] = None
        self._model_name = str(plugin_cfg.get("model", DEFAULT_MODEL) or DEFAULT_MODEL)

        self._model = None  # lazy: see the module docstring on memory
        self._model_loading = False
        self._model_load_error = None
        # The downloader's progress line while the engine bundle is fetched, None
        # once it is in. A cold fetch runs for minutes, and a card with no
        # progress is indistinguishable from a hung one.
        self._model_load_status = None
        self._model_lock = threading.Lock()

        # The hand engine is a *second* engine, loaded only when a card asks
        # for hands. Its own lock, not the body engine's: a hand fetch must not
        # block a body start, and the two are fetched independently.
        self._hand_model = None
        self._hand_load_error: Optional[str] = None
        self._hand_model_lock = threading.Lock()

        # Shared resident ST-GCN++ TensorRT engine so stop/start cycles and
        # multi-topic instances reuse one CUDA context and buffer allocation.
        self._action_model = None
        self._action_model_lock = threading.Lock()
        self._segment_model = None
        self._segment_model_lock = threading.Lock()

        self._nodes: dict[str, _PoseNode] = {}
        self._pending_starts: dict[str, threading.Event] = {}
        self._instance_configs: dict[str, dict] = {}
        # What the camera feeding each instance said about its optics. `position`
        # here is a normalised lateral offset, so without a field of view it is
        # dimensionless to everyone downstream; passing the declaration on is
        # what lets a consumer turn it into an angle. Guarded by _nodes_lock.
        self._upstream_camera: dict[str, dict] = {}
        # Guards _nodes, _pending_starts, _instance_configs and _upstream_camera.
        # Every dispatch() runs on its own ThreadingHTTPServer thread, so an
        # unguarded read-modify-write of _nodes can leave a started node
        # unreachable — perception/README.md § "Plugin Concurrency". Never held
        # across node.start()/stop() or a model load.
        self._nodes_lock = threading.RLock()

    # ── config → objects ─────────────────────────────────────────────────

    def _merged_config(self, node_key: str) -> dict:
        icfg = self._instance_configs.get(node_key, {})
        raw_fps = int(icfg.get("fps", self._fps))
        fps = min(raw_fps, self._max_fps) if self._max_fps > 0 else raw_fps
        merged = {
            "confidence": float(icfg.get("confidence", self._confidence)),
            "fps": fps,
            "kpt_confidence": float(icfg.get("kpt_confidence", self._kpt_confidence)),
            "max_persons": int(icfg.get("max_persons", self._max_persons)),
            "publish_keypoints": (_keypoint_level(icfg["publish_keypoints"])
                                  if "publish_keypoints" in icfg
                                  else self._publish_keypoints),
            "publish_bbox": bool(icfg.get("publish_bbox", self._publish_bbox)),
            "publish_overlay": bool(icfg.get("publish_overlay", self._publish_overlay)),
            "action_window_s": float(icfg.get("action_window_s",
                                              self._action_window_s)),
            "action_backend": self._migrate_backend(
                str(icfg.get("action_backend", self._action_backend))),
            "action_min_score": float(icfg.get("action_min_score",
                                               self._action_min_score)),
            "prenorm_mode": str(icfg.get("prenorm_mode", self._prenorm_mode)),
            "min_motion": float(icfg.get("min_motion", self._min_motion)),
            "action_modality": str(icfg.get("action_modality", self._action_modality)),
            "strict_vocabulary": (
                bool(icfg["strict_vocabulary"])
                if "strict_vocabulary" in icfg and icfg["strict_vocabulary"] is not None
                else self._strict_vocabulary
            ),
            "tracker_timeout_s": float(icfg.get("tracker_timeout_s",
                                                self._tracker_timeout_s)),
            "label_hold": int(icfg.get("label_hold", self._label_hold)),
            "activity_interval_s": float(icfg.get(
                "activity_interval_s", self._activity_interval_s)),
            "activity_idle_flush_s": max(0.0, float(icfg.get(
                "activity_idle_flush_s", self._activity_idle_flush_s) or 0.0)),
            "activity_segment_pause_s": max(0.0, float(icfg.get(
                "activity_segment_pause_s", self._activity_segment_pause_s) or 0.0)),
            "activity_stall_backfill_s": max(0.0, float(icfg.get(
                "activity_stall_backfill_s", self._activity_stall_backfill_s) or 0.0)),
            "activity_mode": str(icfg.get("activity_mode", self._activity_mode)),
            "window_maturity_s": float(icfg.get(
                "window_maturity_s", self._window_maturity_s)),
            "min_window_frames": int(icfg.get(
                "min_window_frames", self._min_window_frames)),
            "publish_gesture_events": bool(icfg.get(
                "publish_gesture_events", self._publish_gesture_events)),
            "gesture_whitelist": (_gesture_whitelist(icfg["gesture_whitelist"])
                                  if "gesture_whitelist" in icfg
                                  else self._gesture_whitelist),
            "gesture_hold_s": float(icfg.get("gesture_hold_s",
                                             self._gesture_hold_s)),
            "gesture_release_s": float(icfg.get("gesture_release_s",
                                                self._gesture_release_s)),
            "gesture_cooldown_s": float(icfg.get("gesture_cooldown_s",
                                                 self._gesture_cooldown_s)),
            "gesture_min_score": float(icfg.get("gesture_min_score",
                                                self._gesture_min_score)),
            "hands": (_hands_enabled(icfg["hands"]) if "hands" in icfg
                      else self._hands),
            "hand_interval_s": float(icfg.get("hand_interval_s",
                                              self._hand_interval_s)),
            "hand_max_rois": int(icfg.get("hand_max_rois", self._hand_max_rois)),
            "hand_min_forearm_px": float(icfg.get("hand_min_forearm_px",
                                                  self._hand_min_forearm_px)),
            "hand_hold_s": float(icfg.get("hand_hold_s", self._hand_hold_s)),
            "hand_confidence": float(icfg.get("hand_confidence",
                                              self._hand_confidence)),
            "publish_hand_keypoints": (
                _keypoint_level(icfg["publish_hand_keypoints"])
                if "publish_hand_keypoints" in icfg
                else self._publish_hand_keypoints),
        }
        for key in _THRESHOLD_KEYS:
            if key in icfg and icfg[key] is not None:
                merged[key] = icfg[key]
            elif key in self._plugin_cfg and self._plugin_cfg[key] is not None:
                merged[key] = self._plugin_cfg[key]
        return merged

    def _ensure_hand_model(self):
        """Load the hand engine, once, on first use.

        Separate from `_ensure_model` rather than folded into it: the body
        engine is what a pose card always needs, the hand engine is what it
        only sometimes needs, and on an 8 GB Orin already running vop, depth,
        OCR, ASR and TTS the binding constraint is memory. Folding them would
        make every pose card pay for a channel most of them have off.
        """
        if self._hand_model is not None:
            return self._hand_model
        with self._hand_model_lock:
            if self._hand_model is not None:
                return self._hand_model
            from plugins.hand_runtime import HandEngine, assert_simcc
            from utils.model_downloader import ensure_hand_model
            from utils.model_progress import fetch_status

            model_dir = os.environ.get("HAND_MODEL_DIR", "/models/hand")
            progress_cb, _ = fetch_status(
                lambda text: setattr(self, "_model_load_status", text),
                HAND_MODEL)
            paths = ensure_hand_model(model_dir, progress_cb=progress_cb)
            engine_path = next(path for name, path in paths.items()
                               if name.endswith(".engine"))
            log.info(f"[pose] loading hand engine: {engine_path}")
            # HandEngine, not VisionEngineSession: RTMPose normalises with
            # ImageNet statistics on an unpadded square crop, and the other
            # wrapper letterboxes and scales to [0, 1].
            session = HandEngine(engine_path)
            # Refuse anything that is not a 21-keypoint SimCC head before a
            # frame reaches it: the two output tensors are identical in shape,
            # so a wrong engine cannot be detected from the numbers later.
            shape = assert_simcc(session)
            log.info(f"[pose] hand engine loaded: input={session.input_size}, "
                     f"output={shape}, {N_HAND_KEYPOINTS} keypoints")
            self._hand_model = session
            return self._hand_model

    def _hand_channel_for(self, merged: dict):
        """Build the hand channel for one instance, or None.

        A load failure is recorded and the card continues **without** hands
        rather than refusing to start. The body channel is what answers "is
        somebody calling me" and it works at any distance; losing it because a
        second engine could not be fetched would be the wrong trade. `info`
        carries the error, so this is not silent.
        """
        if not merged["hands"]:
            return None
        try:
            session = self._ensure_hand_model()
        except Exception as error:  # noqa: BLE001 — the card must still work
            self._hand_load_error = str(error)
            log.warning("[pose] hand engine unavailable, running without "
                        "hands: %s", error)
            return None
        self._hand_load_error = None
        return HandChannel(
            session,
            max_rois=merged["hand_max_rois"],
            interval_s=merged["hand_interval_s"],
            min_forearm_px=merged["hand_min_forearm_px"],
            min_conf=merged["kpt_confidence"],
            # The hand detector's own threshold, not the person detector's.
            confidence=merged["hand_confidence"],
            hold_s=merged["hand_hold_s"],
        )

    def _gesture_tracker_for(self, merged: dict) -> GestureEventTracker:
        """Build the gesture state machine for one instance.

        Always built, even when `publish_gesture_events` is off: the node
        advances it either way so that switching the topic on mid-run does not
        inherit a state machine that still believes a gesture from minutes ago
        is being held. It is pure logic and costs nothing to run.
        """
        return GestureEventTracker(
            merged["gesture_whitelist"],
            hold_s=merged["gesture_hold_s"],
            release_s=merged["gesture_release_s"],
            cooldown_s=merged["gesture_cooldown_s"],
            min_score=merged["gesture_min_score"],
        )

    def _ensure_action_model(self):
        """Load the skeleton-action TensorRT engine once and reuse it."""
        if self._action_model is not None:
            return self._action_model
        with self._action_model_lock:
            if self._action_model is not None:
                return self._action_model
            from plugins.pose_stgcn import load_action_engine

            self._action_model = load_action_engine()
            return self._action_model

    def _classifier_for(self, merged: dict):
        """Build the configured action backend.

        Falls back to `rules` when a temporal backend cannot be had — there is
        no published action engine yet, and a robot with no route to COS is the
        other case. The fallback is *recorded* rather than silent: a card
        running geometry while its config says `hybrid` is exactly the kind of
        divergence that gets diagnosed as "the model is bad".
        """
        thresholds = {key: merged[key] for key in _THRESHOLD_KEYS if key in merged}
        thresholds.setdefault("kpt_confidence", merged["kpt_confidence"])
        name = merged["action_backend"]
        self._backend_fallback = None
        if name == "rules":
            return build_backend("rules", thresholds=thresholds,
                                 action_window_s=merged["action_window_s"])

        try:
            return build_backend(
                name,
                thresholds=thresholds,
                action_window_s=merged["action_window_s"],
                window_s=max(merged["action_window_s"], DEFAULT_WINDOW_S),
                min_score=merged["action_min_score"],
                prenorm_mode=merged["prenorm_mode"],
                min_motion=merged["min_motion"],
                modality=merged["action_modality"],
                strict_vocabulary=merged["strict_vocabulary"],
                window_maturity_s=merged["window_maturity_s"],
                min_window_frames=merged["min_window_frames"],
                engine_loader=self._ensure_action_model,
            )
        except Exception as error:  # noqa: BLE001 — the card must still work
            self._backend_fallback = (
                f"action_backend={name!r} unavailable ({error}); "
                f"running the geometry rules instead")
            log.warning("[pose] %s", self._backend_fallback)
            return build_backend("rules", thresholds=thresholds,
                                 action_window_s=merged["action_window_s"])

    def _segment_backend_for(self, merged: dict):
        if merged["activity_mode"] != "segment" or merged["action_backend"] == "rules":
            return None
        from plugins.pose_segment import SegmentActionBackend

        with self._segment_model_lock:
            if self._segment_model is None:
                prev_loading = self._model_loading
                self._model_loading = True
                try:
                    directory = os.environ.get("ACTION_SEGMENT_MODEL_DIR", "").strip()
                    if not directory:
                        from utils.model_downloader import ensure_segment_action_model
                        from utils.model_progress import fetch_status

                        progress_cb, _ = fetch_status(
                            lambda text: setattr(self, "_model_load_status", text),
                            "action-segment",
                        )
                        paths = ensure_segment_action_model(progress_cb=progress_cb)
                        directory = os.path.dirname(paths["models.json"])
                    self._model_load_status = "Loading action-segment engines..."
                    model = SegmentActionBackend.from_directory(
                        self._model, directory)
                    model.warmup(
                        include_rgb=(os.environ.get("ACTION_SEGMENT_WARMUP_RGB") == "1")
                    )
                    self._segment_model = model
                finally:
                    self._model_load_status = None
                    self._model_loading = prev_loading
        return SegmentActionBackend(
            self._model, self._segment_model.body._engine,
            self._segment_model.rgb_engine,
            min_score=merged["action_min_score"], confidence=merged["confidence"],
            ntu_rgb_weight=self._segment_model.ntu_rgb_weight,
            crop_mode=self._segment_model.crop_mode,
            router=self._segment_model.router,
            rgb_head=self._segment_model.rgb_head)

    # ── engine ───────────────────────────────────────────────────────────

    def _ensure_model(self):
        if self._model is not None:
            return
        with self._model_lock:
            if self._model is not None:
                return

            # Fix the broken system cv2 on some Jetson BSPs (circular import in
            # mat_wrapper) and stub imshow for headless containers. ultralytics
            # is not in this path at all — the engine runs through
            # utils.tensorrt_runtime — but the letterbox and decode use cv2.
            # Lifted from plugins/vop.py; same images, same breakage.
            try:
                import cv2
                _ = cv2.IMREAD_COLOR
            except (ImportError, AttributeError):
                import importlib.util
                import sys as _sys
                import glob as _glob
                candidates = _glob.glob(
                    "/usr/lib/python*/dist-packages/cv2/python-*/cv2.cpython-*.so")
                if candidates:
                    spec = importlib.util.spec_from_file_location("cv2", candidates[0])
                    module = importlib.util.module_from_spec(spec)
                    spec.loader.exec_module(module)
                    _sys.modules["cv2"] = module
                    import cv2
                else:
                    import cv2  # let it fail naturally

            if not hasattr(cv2, 'imshow'):
                cv2.imshow = lambda *a, **k: None
                cv2.waitKey = lambda *a, **k: 0
                cv2.destroyAllWindows = lambda *a, **k: None
            if hasattr(cv2, "setNumThreads"):
                try:
                    cv2.setNumThreads(1)
                except Exception:
                    pass

            from plugins.vision_runtime import VisionEngineSession

            engine_path = self._resolve_engine()
            log.info(f"[pose] loading engine: {engine_path}")
            self._model = VisionEngineSession(engine_path, shared_scratch=True)
            log.info(f"[pose] engine loaded: {self._model_name} "
                     f"input={self._model.input_size}, "
                     f"{N_KEYPOINTS} keypoints")

    def _resolve_engine(self) -> str:
        """Path to the pose engine for this machine's TensorRT.

        A path in config wins, so a dev box can point at a locally built engine;
        otherwise the pinned bundle is fetched. There is no `.pt` fallback —
        dropping back to PyTorch silently would cost ~8x per frame and look like
        nothing was wrong (measured for vop on an Orin NX).
        """
        configured = (os.environ.get("POSE_ENGINE_PATH") or
                      self._model_name or "").strip()
        if configured.endswith(".engine") and os.path.isfile(configured):
            return configured

        from utils.model_downloader import ensure_pose_model
        from utils.model_progress import fetch_status

        model_dir = os.environ.get("POSE_MODEL_DIR", "/models/pose")
        progress_cb, _ = fetch_status(
            lambda text: setattr(self, "_model_load_status", text), DEFAULT_MODEL)
        paths = ensure_pose_model(model_dir, progress_cb=progress_cb)
        return next(p for name, p in paths.items() if name.endswith(".engine"))

    def _require_engine(self):
        """Return a loaded engine, loading it on demand.

        A photo question is useful with no instance running — "what is this
        person doing" comes before pointing a camera anywhere — so it triggers
        the same single-flight load a `start` would and waits, rather than
        reporting `loading` and making the caller poll. Each tools/call has its
        own thread, so blocking here blocks nothing else. Same rule as vop/face.
        """
        self._ensure_model()
        return self._model

    # ── one-shot recognition ─────────────────────────────────────────────

    def _recognize_image(self, args: dict, url_action: str) -> dict:
        """Decode one image and read the people in it once."""
        cfg = dict(self._plugin_cfg)
        try:
            data, source = load_image_bytes(args, cfg, url_action=url_action)
        except BadInput as error:
            return error.as_result()

        import cv2

        started = time.time()
        frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            return BadInput(
                "could not decode that file as an image — check it is a real "
                "picture and not, say, HTML returned by a redirect", source,
            ).as_result()

        try:
            model = self._require_engine()
        except Exception as error:  # noqa: BLE001 — surfaced to the caller
            log.error(f"[pose] engine load failed during recognize: {error}",
                      exc_info=True)
            return {"ok": False, "reason": "engine_unavailable", "detail": str(error)}

        confidence = args.get("confidence")
        confidence = (float(confidence) if confidence not in (None, "")
                      else self._confidence)

        from plugins.vision_runtime import decode_poses

        merged = self._merged_config(args.get("instance_id", "") or _DEFAULT_INSTANCE)
        classifier = self._classifier_for(merged)
        outputs, meta = model.infer(frame)
        boxes, scores, keypoints = decode_poses(outputs, meta, confidence)

        height, width = frame.shape[:2]
        half_w, half_h = max(width / 2.0, 1.0), max(height / 2.0, 1.0)
        order = np.argsort(np.asarray(scores, dtype=np.float32))[::-1]
        order = order[:merged["max_persons"]]

        persons = []
        for rank, index in enumerate(order, start=1):
            box = boxes[index]
            kpts = keypoints[index]
            frame_features = PoseFrame(0.0, box, kpts, merged["kpt_confidence"])
            verdict = classifier.classify_frame(frame_features)
            cx = (float(box[0]) + float(box[2])) / 2.0
            cy = (float(box[1]) + float(box[3])) / 2.0
            persons.append({
                "id": rank,
                "score": round(float(scores[index]), 2),
                "box": [float(v) for v in box],
                "keypoints": kpts,
                "position": [round((cx - half_w) / half_w, 3),
                             round((cy - half_h) / half_h, 3)],
                "verdict": verdict,
            })

        # Hands, for a photo too. Unlike the gesture transitions — which are
        # durations over consecutive frames and cannot come from one image —
        # a hand's 21 keypoints are perfectly readable from a still, and a
        # card answering `recognize_by_photo` with a body skeleton and no
        # fingers while `hands` is on looks broken rather than unimplemented.
        #
        # A fresh channel per call, not the node's: the node's carries a
        # per-track cache and a throttle, and a photo has neither consecutive
        # frames nor real track ids to key them on.
        loose_hands = []
        if merged["hands"]:
            hand_note, loose_hands = self._hands_for_photo(persons, frame, merged)
        else:
            hand_note = None

        # Echo onto the card's topics when an instance is running, so a
        # topic-less card wired into the canvas shows data flowing — the only
        # reason it is startable without a camera. Purely additive, and
        # deliberately not reported back: which topic the echo went out on is
        # not what the caller asked, and every field here is re-read by the
        # model on every turn. Same call as vop's and visual_depth's.
        self._publish_one_shot(args.get("instance_id", ""), persons, frame, started)

        # The full keypoints always go back in this reply, unlike the stream:
        # it is asked for once and read once, so trimming it saves nothing, and
        # a caller who cannot see the frame has no other way to get them.
        return {
            "ok": True,
            "source": source,
            "image_size": [width, height],
            "confidence_threshold": confidence,
            "count": len(persons),
            "latency_ms": int((time.time() - started) * 1000),
            "keypoint_names": (merged_keypoint_names(COCO_KEYPOINTS)
                               if merged["hands"]
                               else list(COCO_KEYPOINTS)),
            # Said plainly rather than left for the caller to notice: a single
            # image cannot support waving, walking, turning or a fall, so
            # answering "raising_hand" to "is she waving" would be answering a
            # narrower question than was asked.
            "temporal": False,
            "unavailable_activities": list(TEMPORAL_ACTIVITIES),
            "note": ("单张图片只能判姿势和手臂动作；挥手、走动、转身、跌倒需要"
                     "连续画面，请把卡片连上摄像头后看 {topic}/poses"),
            "persons": [
                {
                    "id": person["id"],
                    "score": person["score"],
                    "bbox": [round(v, 1) for v in person["box"]],
                    "position": person["position"],
                    "posture": person["verdict"].get("posture"),
                    "posture_confidence": person["verdict"].get(
                        "posture_confidence", 0.0),
                    **({"activity": person["verdict"]["activity"]["name"],
                        "activity_zh": person["verdict"]["activity"]["name_zh"],
                        "activity_score": person["verdict"]["activity"]["score"]}
                       if person["verdict"].get("activity") else {}),
                    "evidence": person["verdict"].get("evidence", {}),
                    **({"point_direction": person["verdict"]["point_direction"]}
                       if person["verdict"].get("point_direction") else {}),
                    "keypoints": _full_keypoints(person["keypoints"]),
                    **({"hands": {
                        side: _full_keypoints(value)
                        for side, value in (person.get("hands") or {}).items()
                        if value is not None}}
                       if merged["hands"] else {}),
                    **({"hand_gestures": person["hand_gestures"],
                        "hand_gesture_evidence": person.get(
                            "hand_gesture_evidence", {})}
                       if person.get("hand_gestures") else {}),
                }
                for person in persons
            ],
            **({"hands": hand_note} if hand_note else {}),
            # Hands found without an arm to attach them to. Reported apart from
            # `persons` and without a left/right, because without the body
            # there is nothing that knows whose hand it is or which one — and
            # guessing that from appearance is exactly what deriving the side
            # from the wrist exists to avoid.
            **({"unattached_hands": [
                {"score": round(score, 2),
                 "keypoints": _full_keypoints(points),
                 # Named too, when asked. The shape rules need no body — they
                 # read the hand's own geometry — so the one thing an
                 # unattached hand cannot say is which hand it is.
                 "gesture": classify_hand(
                     points, allowed=merged["gesture_whitelist"]).get("gesture")}
                for points, score in loose_hands]} if loose_hands else {}),
        }

    def _hands_for_photo(self, persons: list, frame, merged: dict) -> tuple:
        """Run the hand channel over one photo. Returns a note for the reply.

        The note matters as much as the keypoints: a photo that produced no
        hands has four innocent explanations (too far, wrist occluded, elbow
        occluded, nothing found in the crop) and one real failure, and from
        the caller's side they all look like "no fingers".
        """
        try:
            session = self._ensure_hand_model()
        except Exception as error:  # noqa: BLE001 — the bodies still answer
            self._hand_load_error = str(error)
            return ({"ok": False, "reason": "engine_unavailable",
                     "detail": str(error)}, [])
        channel = HandChannel(
            session,
            # Every hand in the picture: a photo is asked for once and read
            # once, so the per-frame budget that protects the stream does not
            # apply.
            max_rois=max(1, 2 * len(persons)),
            interval_s=0.0,
            min_forearm_px=merged["hand_min_forearm_px"],
            min_conf=merged["kpt_confidence"],
            confidence=merged["hand_confidence"],
            # No hold: there is no previous frame to hold anything from, and a
            # fresh channel has nothing cached anyway.
            hold_s=0.0,
        )
        if persons:
            channel.update(persons, frame, 0.0)
            for person in persons:
                name_hand_shapes(person, merged["gesture_whitelist"])
        found = sum(1 for p in persons
                    for v in (p.get("hands") or {}).values() if v is not None)
        note = {"ok": True, "found": found, "ran": channel.ran,
                "skipped": dict(channel.skipped)}
        if channel.last_error:
            note["infer_error"] = channel.last_error

        # No arm to crop from — a photograph of a hand alone, or a body whose
        # elbows are out of frame. The engine is a hand detector too, and a
        # photo has no per-frame budget, so look at the whole image. The
        # stream deliberately does not do this: there it would run the engine
        # on exactly the frames where nobody's arms are visible.
        loose = []
        if not found:
            loose = hands_in_frame(session, frame,
                                   confidence=merged["hand_confidence"])
            if loose:
                note["unattached"] = len(loose)
                note["note"] = (
                    "画面里没有可用的手臂（肘或腕不可见），所以这些手是直接在整幅"
                    "图上检到的，没有归属到人、也没有左右之分 —— 左右手是由它接在"
                    "哪只手腕上决定的，没有身体就无从判断。"
                    "整幅图当作框喂给一个 top-down 模型，正是它本来的用法，所以"
                    "这条路径的精度和正常路径相当 —— 真机上拿一张手部特写目视"
                    "验证过。（上一个手部模型在这条路径上会拟合出一只偏小 40% 的"
                    "手，换模型后不再如此。）")
        if not found and not loose:
            note["hint"] = (
                "没有解出手。too_far / wrist_occluded / elbow_occluded 是几何闸门"
                "（手腕或肘看不见、或人太远），ran>0 而 found=0 则是裁剪框里没检到手"
                "—— 手在画面里太小或太大都会这样。整幅图兜底也没检到")
        return note, loose

    def _publish_one_shot(self, instance_id: str, persons: list, frame,
                          started: Optional[float] = None) -> Optional[str]:
        with self._nodes_lock:
            node = self._nodes.get(instance_id) if instance_id else None
            if node is None:
                node = self._nodes.get(_DEFAULT_INSTANCE)
            if node is None and len(self._nodes) == 1:
                node = next(iter(self._nodes.values()))
        if node is None:
            return None
        try:
            node.publish_persons(persons, frame, started)
            return node._output_topic
        except Exception as error:  # noqa: BLE001 — never fail the answer on this
            log.warning(f"[pose] could not echo one-shot result: {error}")
            return None

    # ── node lifecycle ───────────────────────────────────────────────────

    def _register_pending_start(self, node_key: str) -> threading.Event:
        """Register a fresh cancellation token for an in-flight start."""
        cancel_event = threading.Event()
        with self._nodes_lock:
            prev = self._pending_starts.get(node_key)
            if prev is not None:
                prev.set()
            self._pending_starts[node_key] = cancel_event
        return cancel_event

    def _clear_pending_start(self, node_key: str, cancel_event: threading.Event) -> None:
        """Remove a pending-start token only if it is still the active one."""
        with self._nodes_lock:
            if self._pending_starts.get(node_key) is cancel_event:
                self._pending_starts.pop(node_key, None)

    def _cancel_all_pending_starts(self) -> None:
        """Cancel and clear every pending start across all instances."""
        with self._nodes_lock:
            pending_events = list(self._pending_starts.values())
            self._pending_starts.clear()
        for pending in pending_events:
            pending.set()

    def _start_node(self, node_key: str, input_topic: str,
                    cancel_event: Optional[threading.Event] = None) -> Optional[_PoseNode]:
        """Create and start a _PoseNode for the given topic.

        Builds optional model backends outside `_nodes_lock` so cold bundle
        downloads never block `info()` or a concurrent `stop()`. Registers a
        cancellable pending-start token before slow model work and checks it
        again atomically before node registration so a concurrent `stop()`
        cancels an in-flight cold start without leaking a node or ROS
        subscription (perception/README.md § "Plugin Concurrency").
        """
        with self._nodes_lock:
            if node_key in self._nodes:
                if (cancel_event is not None
                        and self._pending_starts.get(node_key) is cancel_event):
                    self._pending_starts.pop(node_key, None)
                return self._nodes[node_key]
            if cancel_event is None:
                cancel_event = threading.Event()
                prev = self._pending_starts.get(node_key)
                if prev is not None:
                    prev.set()
                self._pending_starts[node_key] = cancel_event
            elif (cancel_event.is_set()
                  or self._pending_starts.get(node_key) is not cancel_event):
                return None
            merged = self._merged_config(node_key)
        suffix = node_key.replace("/", "_").replace("-", "_").lstrip("_")
        try:
            classifier = self._classifier_for(merged)
            segment_backend = self._segment_backend_for(merged)
            gesture_tracker = self._gesture_tracker_for(merged)
            hand_channel = self._hand_channel_for(merged)
            if cancel_event.is_set():
                return None
            with self._nodes_lock:
                if (cancel_event.is_set()
                        or self._pending_starts.get(node_key) is not cancel_event
                        or node_key in self._nodes):
                    return None
                node = _PoseNode(
                    input_topic or None, self._model, merged["confidence"],
                    merged["fps"], node_suffix=suffix,
                    classifier=classifier,
                    kpt_confidence=merged["kpt_confidence"],
                    max_persons=merged["max_persons"],
                    publish_keypoints=merged["publish_keypoints"],
                    publish_bbox=merged["publish_bbox"],
                    publish_overlay=merged["publish_overlay"],
                    label_hold=merged["label_hold"],
                    activity_interval_s=merged["activity_interval_s"],
                    activity_idle_flush_s=merged["activity_idle_flush_s"],
                    activity_segment_pause_s=merged["activity_segment_pause_s"],
                    activity_stall_backfill_s=merged["activity_stall_backfill_s"],
                    segment_backend=segment_backend,
                    tracker_timeout_s=merged["tracker_timeout_s"],
                    gesture_tracker=gesture_tracker,
                    publish_gesture_events=merged["publish_gesture_events"],
                    hand_channel=hand_channel,
                    publish_hand_keypoints=merged["publish_hand_keypoints"],
                    hand_gestures=merged["gesture_whitelist"],
                )
                self._executor.add_node(node)
                self._nodes[node_key] = node
                self._pending_starts.pop(node_key, None)
        finally:
            self._clear_pending_start(node_key, cancel_event)
        node.start()
        log.info(f"[pose] node started (background): {input_topic}")
        return node

    def _retire_node(self, node_key: str) -> Optional[dict]:
        """Stop, unregister and destroy one node. Returns its stop() result."""
        with self._nodes_lock:
            pending = self._pending_starts.pop(node_key, None)
            node = self._nodes.pop(node_key, None)
            # Goes with the node: a re-wired card answering info() with the
            # optics of a camera it is no longer fed by is worse than answering
            # with nothing, because downstream cannot tell the difference.
            self._upstream_camera.pop(node_key, None)
        if pending is not None:
            pending.set()
        if node is None:
            return None
        node.request_stop()
        result = node.retire()
        # remove-then-destroy via the shared helper: the node must leave the
        # executor before any handle is destroyed, or the spin thread dies on
        # InvalidHandle and takes every subscription in the process with it. It
        # must be destroyed and not merely removed, or the publishers and the
        # ROS node name leak and the next start trips "Publisher already
        # registered".
        dispose_node(self._executor, node, label=f"pose/{node_key}")
        # Drop the last local reference before collecting retired ROS node cycles.
        del node
        gc.collect()
        return result

    def shutdown(self) -> None:
        """Cancel all pending starts and retire running nodes on bundle exit."""
        self._cancel_all_pending_starts()
        with self._nodes_lock:
            keys = list(self._nodes.keys())
        for key in keys:
            self._retire_node(key)

    def _loading_camera_info(self, args: dict, instance_id: str) -> dict:
        """`{"camera_info": [...]}` for an `info()` answered while loading.

        Recorded at `start`, which happens before the engine begins loading, so
        it is available here. vop's version of this reply dropped it, and a
        consumer that started while the card was still loading got no camera
        declaration at all with nothing saying so — reproducible only on a cold
        container, which is why it took a robot to find.
        """
        from plugins.camera_info import inherit

        topic = args.get("input_topic") or ""
        if not topic:
            topics = args.get("input_topics") or []
            topic = topics[0] if topics else ""
        key = instance_id or topic or _DEFAULT_INSTANCE
        with self._nodes_lock:
            upstream = self._upstream_camera.get(key) or {}
        declared = inherit(upstream, topic=output_topic_for(topic),
                           fmt="data/json", stage="perception/pose")
        return {"camera_info": declared} if declared else {}

    # ── MCP surface ──────────────────────────────────────────────────────

    def get_tools(self) -> list:
        return TOOLS

    def dispatch(self, name: str, args: dict) -> dict | None:
        action = args.get("action", name)
        instance_id = args.get("instance_id", "")

        if action == "info":
            return self._info(args, instance_id)

        elif action == "start":
            return self._start(args, instance_id)

        elif action == "stop":
            if instance_id:
                result = self._retire_node(instance_id)
                return result if result is not None else {"state": "idle"}
            self._cancel_all_pending_starts()
            with self._nodes_lock:
                keys = list(self._nodes.keys())
            stopped = [key for key in keys if self._retire_node(key) is not None]
            return ({"state": "idle", "stopped_instances": stopped} if stopped
                    else {"state": "idle"})

        elif action in ("recognize_by_photo", "recognize_by_url"):
            return self._recognize_image(args, url_action="recognize_by_url")

        elif action == "list_actions":
            effective = self._effective_backend()
            vocab_size = 126 if self._strict_vocabulary else 60
            with self._nodes_lock:
                for node in self._nodes.values():
                    learned = getattr(node._classifier, "learned", node._classifier)
                    if getattr(learned, "vocab_size", 60) == 126:
                        vocab_size = 126
                        break
            return {
                "ok": True,
                "backend": effective,
                # Two vocabularies, because two questions are being answered.
                "postures": sorted(POSTURE_LABELS_ZH),
                "activities": (action_vocabulary(vocab_size)
                               if effective != "rules" else []),
                "backend_note": (
                    "hybrid：posture（身体是什么姿势）来自关键点几何，单帧可判；"
                    "activity（人在做什么）来自 ST-GCN++，用它自己的 NTU-60 词表，"
                    "需要画面里有运动。两者答的不是同一个问题 —— NTU-60 的 60 个类"
                    "全是「某人正在做某事」，没有「静止」这个答案，所以站着不动的人"
                    "只有 posture；而几何没有「挥手长什么样」的先验。"
                    "跌倒是唯一的告警类，要模型得分过 0.75 且几何同意身体不直立"
                    if effective == "hybrid" else
                    "rules：只用关键点几何，不加载动作模型。没有 activity 这一路"),
                # Folded in here rather than given its own `list_gestures`
                # action: a vocabulary split across two queries is one an agent
                # looks up in the wrong place.
                "gestures": {
                    "enabled": self._publish_gesture_events,
                    "topic_suffix": "/poses/gesture",
                    "whitelist": list(self._gesture_whitelist),
                    "available": list(DEFAULT_GESTURES),
                    "optional": list(OPTIONAL_GESTURES),
                    "hand_shapes": gesture_catalogue(),
                    "hand_shapes_note": (
                        "需要 hands: gesture。这些是单帧的手型，由 21 个关键点的"
                        "几何判定，不额外跑模型。thumbs_up 在词表里但默认不开 —— "
                        "拇指的判据只在三张照片上标定过，不够"),
                    "note": ("手势是 activity 的一个子集，单独发在稀疏的 "
                             "{topic}/poses/gesture 上：只在开始/结束各一条，"
                             "带 priority 字段。默认那三个都从 COCO-17 骨架读，"
                             "不依赖手部模型，所以人在多远都有效 —— 远处召唤走的"
                             "就是这条。optional 里的只有骨架动作模型给，而它没有"
                             "「没在做手势」这个类，所以默认不开"),
                },
                "actions": action_catalogue(),
                "note": ("姿态标签来自关键点几何，事件标签（跌倒）判的是「转换」"
                         "而不是终态 —— 躺在地上和躺在沙发上是同一个终态。"
                         "跌倒阈值与机位强相关，必须在真机上按相机高度和俯仰角调。"
                         "单目正面视角下「跌倒」和「蹲下再趴下」几乎不可分，"
                         "侧视角可靠得多。"),
                "limitations": {
                    "needs_stream": list(TEMPORAL_ACTIVITIES),
                    "occluded_lower_body": ("看不到髋/膝时姿态一律报 unknown —— "
                                            "坐在桌子后面和站在桌子后面的躯干轴"
                                            "完全一样，猜一个比不猜更糟"),
                    "identity": ("track id 只在人不离开画面期间有效，不是认人。"
                                 "要认人用 face_recognition 卡片"),
                },
            }

        elif action == "config":
            return self._config(args, instance_id)

        return None

    def _info(self, args: dict, instance_id: str) -> dict:
        base = {"name": "PosePerception", "manufacture": "Embodied",
                "model": self._model_name}
        if self._model_loading:
            return {
                **base,
                "state": "loading",
                "desc": self._model_load_status or "Loading pose engine...",
                # The declaration does not wait for the engine — see
                # _loading_camera_info.
                **self._loading_camera_info(args, instance_id),
            }
        if self._model_load_error:
            return {**base, "state": "error",
                    "desc": f"Engine load failed: {self._model_load_error}"}

        with self._nodes_lock:
            nodes = dict(self._nodes)
        instances = {
            key: {
                "input": node._input_topic,
                "output": node._output_topic,
                "skeleton_output": node._skeleton_topic,
                "overlay_output": (node._overlay_topic
                                   if node._publish_overlay else None),
                "confidence": node._confidence,
                "fps": node._fps,
                "kpt_confidence": node._kpt_confidence,
                "max_persons": node._max_persons,
                "publish_keypoints": node._publish_keypoints,
                "publish_bbox": node._publish_bbox,
                "publish_overlay": node._publish_overlay,
                "detect_count": node._detect_count,
                "activity_mode": "segment" if node._segment_backend is not None else "rolling",
                "segments_recognized": node._segment_count,
                **({"live_segments_recognized": node._live_segment_count}
                   if node._segment_backend is not None else {}),
                "persons_last_frame": node._person_count,
                "last_actions": dict(node._last_actions),
                "gesture_output": (node._gesture_topic
                                   if node._pub_gesture is not None else None),
                # Why an empty gesture stream is empty. Without these three a
                # silent topic is indistinguishable between "nobody gestured",
                # "the whitelist excludes what they did" and "the dwell is set
                # longer than anybody holds a hand up".
                "gesture_whitelist": (list(node._gesture_tracker.gestures)
                                      if node._gesture_tracker else []),
                "gesture_event_count": node._gesture_count,
                "recent_gestures": list(node._recent_gestures[-5:]),
                "hands": node._hand_channel is not None,
                # Why there are no hands, when there are none. Four innocent
                # reasons and one broken one, and from outside they look the
                # same: too_far / wrist_occluded / elbow_occluded are the
                # geometry gate, throttled is the budget, and hand_infer_error
                # is the real failure.
                **({"hand_ran": node._hand_channel.ran,
                    "hand_skipped": dict(node._hand_channel.skipped),
                    "hand_input": node._hand_channel.input_size,
                    **({"hand_infer_error": node._hand_channel.last_error}
                       if node._hand_channel.last_error else {})}
                   if node._hand_channel is not None else {}),
            }
            for key, node in nodes.items()
        }

        input_topic = args.get("input_topic", "")
        if not input_topic:
            topics_list = args.get("input_topics") or []
            if topics_list:
                input_topic = topics_list[0]
        if instance_id and instance_id in nodes:
            input_topic = nodes[instance_id]._input_topic
        elif not input_topic and nodes:
            input_topic = next(iter(nodes.values()))._input_topic

        topics_in = ([{"topic": input_topic, "format": "image/jpeg"}]
                     if input_topic else [])
        topics_out = []
        if input_topic or nodes:
            topics_out = [
                {"topic": output_topic_for(input_topic), "format": "data/json"},
                {"topic": skeleton_topic_for(input_topic), "format": "sensor/pose2d"},
            ]
            if any(node._pub_gesture is not None for node in nodes.values()) or (
                    not nodes and self._publish_gesture_events):
                topics_out.append({"topic": gesture_topic_for(input_topic),
                                   "format": "data/json"})
            if any(node._publish_overlay for node in nodes.values()) or (
                    not nodes and self._publish_overlay):
                topics_out.append({"topic": overlay_topic_for(input_topic),
                                   "format": "image/jpeg"})

        info = {
            **base,
            "state": "running" if instances else "idle",
            "keypoints": N_KEYPOINTS,
            "keypoint_names": list(COCO_KEYPOINTS),
            "action_backend": self._action_backend,
            "action_backend_effective": self._effective_backend(),
            "postures": sorted(POSTURE_LABELS_ZH),
            "instances": instances,
            "topic_in": topics_in,
            "topic_out": topics_out,
            "desc": ("COCO-17 human keypoints + action labels (TensorRT); "
                     "lean JSON for the agent, full skeleton for the dashboard"),
        }

        # Why the configured backend is not the one running, when that is the
        # case. Without this the card looks like it chose the geometry.
        if self._backend_fallback:
            info["action_backend_note"] = self._backend_fallback
        if self._backend_migrated:
            info["action_backend_migrated"] = self._backend_migrated

        # The *effective* state, not the card-level default. A card whose hand
        # channel was switched on per instance reported `hands: off` here while
        # plainly running hands — the same class of mistake as a card looking
        # like it chose to have no hands. Found on Orin 5, not in any test,
        # because the tests all configured the card level.
        running_hands = any(node._hand_channel is not None
                            for node in nodes.values())
        info["hands"] = bool(running_hands or self._hands)
        if info["hands"]:
            info["hand_model"] = HAND_MODEL
            info["hand_keypoint_names"] = list(HAND_KEYPOINTS)
            info["hand_note"] = (
                "手部只在近处有效：从原生分辨率裁 ROI 上采样后约 3.5m 以内，"
                "整帧模式只到 0.7m。远处招手请用身体层的 raising hand / "
                "hand waving（见 {topic}/poses/gesture），它们从 COCO-17 读出来，"
                "不依赖这个 engine。手部的失效方式是「自信地判错」而不是判不出来，"
                "所以距离闸门是 hand_min_forearm_px 这个几何量，不是模型置信度")
        # A card configured for hands and running without them, with the
        # reason. Without this the card looks like it chose to have no hands.
        if self._hand_load_error:
            info["hand_engine_error"] = self._hand_load_error

        # A backend can construct fine and then fail on every inference — the
        # engine is fetched lazily, and there is no published action engine yet.
        # Reported, because otherwise the card says `hybrid` while answering
        # from geometry and the model gets blamed for the geometry's mistakes.
        engine_errors = {
            key: node._classifier.last_error
            for key, node in nodes.items()
            if getattr(node, "_classifier", None) is not None
            and node._classifier.last_error
        }
        if engine_errors:
            info["action_engine_error"] = engine_errors

        # What the model last actually scored. Without this, an empty activity
        # field is indistinguishable between "the model was never asked" (no
        # motion), "nothing cleared the threshold", and "the engine is broken".
        predictions = {key: node._last_prediction
                       for key, node in nodes.items() if node._last_prediction}
        if predictions:
            info["last_prediction"] = predictions

        # A temporal backend classifies a *clip*, so it is starved by a low fps
        # in a way the geometry is not. Said here rather than enforced: a thin
        # window still beats no actions, but a quietly starved model looks like
        # a wrong model, and that is weeks of misdirected tuning.
        if self._action_backend != "rules":
            configured_fps = [node._fps for node in nodes.values()] or [self._fps]
            if min(configured_fps) < MIN_FPS_FOR_TEMPORAL_BACKEND:
                info["action_fps_note"] = (
                    f"fps={min(configured_fps)} 对 action_backend="
                    f"{self._action_backend!r} 偏低：模型判的是一段视频，"
                    f"{self._action_window_s}s 窗口在这个帧率下只有约 "
                    f"{int(min(configured_fps) * self._action_window_s)} 帧真实数据，"
                    f"要被重采样到 engine 的 48 帧 —— 大部分是插值出来的。"
                    f"挥手/跌倒这类动作建议 fps >= "
                    f"{MIN_FPS_FOR_TEMPORAL_BACKEND}")

        # Pass the camera's optics on. Nothing about the picture's geometry
        # changes here — this card reads the frame and publishes text — so the
        # declaration goes through with only `pipeline` extended, and in
        # particular width/height and K are left exactly as they came. A
        # consumer needs the field of view to turn `position` into an angle at
        # all, and the `id` on this port is what catches camera A's people being
        # paired with camera B's distances.
        if topics_out:
            from plugins.camera_info import inherit
            key = instance_id if instance_id in nodes else (
                next(iter(nodes), None) if nodes
                else (instance_id or input_topic or _DEFAULT_INSTANCE))
            with self._nodes_lock:
                upstream = self._upstream_camera.get(key) or {}
            declared = inherit(upstream, topic=topics_out[0]["topic"],
                               fmt="data/json", stage="perception/pose")
            if declared:
                info["camera_info"] = declared
            elif input_topic:
                info["camera_info_note"] = (
                    "上游相机没有声明 camera_info —— 本卡片报的 position 是归一化"
                    "横向偏移，下游拿不到视场角就没法换算成角度。相机卡片补上声明"
                    "即可，见 phanthymotus-driver/README_dev.md 的 Camera Parameters")
        return info

    def _migrate_backend(self, name: str) -> str:
        """Carry a withdrawn backend name onto its replacement, loudly.

        A card saved while `stgcn` was offered keeps working — refusing it would
        turn an upgrade into a broken card — and `hybrid` is what its owner
        wanted anyway: the learned labels, plus the postures that backend cannot
        produce at all.
        """
        replacement = WITHDRAWN_BACKENDS.get(name)
        if replacement is None:
            return name
        self._backend_migrated = (
            f"action_backend={name!r} has been withdrawn and this card now runs "
            f"{replacement!r}. Alone it has no `standing` or `sitting` class — "
            f"NTU-60 is built from actions and a motionless person is not one — "
            f"and a static clip does not make it abstain: a real person lying on "
            f"pavement came back as \"play with phone/tablet\" at 0.997.")
        log.warning("[pose] %s", self._backend_migrated)
        return replacement

    def _effective_backend(self) -> str:
        """The backend actually running, which is not always the configured one."""
        return "rules" if self._backend_fallback else self._action_backend

    def _start(self, args: dict, instance_id: str) -> dict:
        input_topic = args.get("input_topic")
        if not input_topic:
            topics_list = args.get("input_topics") or []
            if topics_list:
                input_topic = topics_list[0]
        # No topic is a supported mode, as in vop and tts: the card comes up
        # on-demand, loads the engine, owns its publishers and answers
        # recognize_by_photo. It simply has nothing to subscribe to.
        node_key = instance_id or input_topic or _DEFAULT_INSTANCE
        # Recorded before the node starts, and recorded even when empty, so a
        # restart that no longer carries a declaration replaces the old entry
        # rather than leaving one claiming a camera that is no longer wired.
        if input_topic:
            from plugins.camera_info import for_topic as _camera_for_topic
            with self._nodes_lock:
                self._upstream_camera[node_key] = _camera_for_topic(
                    args.get("camera_info"), input_topic)

        with self._nodes_lock:
            running = self._nodes.get(node_key)
        if running is not None:
            return running.start()

        if self._model is None:
            if self._model_loading:
                return {"state": "loading",
                        "message": (self._model_load_status
                                    or "Engine is still loading, please wait...")}
            if self._model_load_error:
                return {"state": "error",
                        "message": f"Engine failed to load: {self._model_load_error}"}

            cancel_event = self._register_pending_start(node_key)
            self._model_loading = True

            def _bg_start():
                self._model_load_error = None
                self._model_load_status = None
                try:
                    self._ensure_model()
                    self._model_load_status = None
                    if not cancel_event.is_set():
                        self._start_node(
                            node_key, input_topic, cancel_event=cancel_event)
                except Exception as error:  # noqa: BLE001
                    self._model_load_error = str(error)
                    log.error(f"[pose] engine load failed: {error}", exc_info=True)
                finally:
                    self._clear_pending_start(node_key, cancel_event)
                    self._model_load_status = None
                    self._model_loading = False

            threading.Thread(target=_bg_start, daemon=True,
                             name="pose_model_load").start()
            return {"state": "loading", "input": input_topic or "",
                    "output": output_topic_for(input_topic),
                    "message": "Engine loading in background, will start automatically"}

        node = self._start_node(node_key, input_topic)
        if node is None:
            return {"state": "idle", "input": input_topic}
        with self._nodes_lock:
            running = self._nodes.get(node_key)
        if running is not node:
            # A concurrent stop retired or replaced it between start and lookup.
            return {"state": "idle", "input": input_topic}
        return running.start()

    def _config(self, args: dict, instance_id: str) -> dict:
        cfg = {k: v for k, v in args.items()
               if k not in ('action', 'instance_id') and v is not None and v != ''}
        if instance_id:
            with self._nodes_lock:
                self._instance_configs[instance_id] = cfg
                active = (instance_id in self._nodes
                          or instance_id in self._pending_starts)
            # A running or pending instance is retired; the next start picks the
            # new config up. Rebuilding thresholds under a live worker would
            # change what the rules mean halfway through a window.
            if active:
                self._retire_node(instance_id)
            return {"status": "configured", "instance_id": instance_id, "config": cfg}

        if "confidence" in cfg:
            self._confidence = float(cfg["confidence"])
        if "fps" in cfg:
            self._fps = int(cfg["fps"])
        if "kpt_confidence" in cfg:
            self._kpt_confidence = float(cfg["kpt_confidence"])
        # The fall thresholds reach a node through _merged_config, which falls
        # back to _plugin_cfg — so this branch has to write there rather than
        # to an attribute. They were the only three of the twenty-eight schema
        # fields with no branch here at all: set without an instance_id they
        # were dropped on the floor while the call still answered "configured".
        for key in _THRESHOLD_KEYS:
            if key != "kpt_confidence" and key in cfg:
                self._plugin_cfg[key] = float(cfg[key])
        if "max_persons" in cfg:
            self._max_persons = int(cfg["max_persons"])
        if "publish_keypoints" in cfg:
            self._publish_keypoints = _keypoint_level(cfg["publish_keypoints"])
        if "publish_bbox" in cfg:
            self._publish_bbox = bool(cfg["publish_bbox"])
        if "publish_overlay" in cfg:
            self._publish_overlay = bool(cfg["publish_overlay"])
        if "publish_gesture_events" in cfg:
            self._publish_gesture_events = bool(cfg["publish_gesture_events"])
        if "gesture_whitelist" in cfg:
            self._gesture_whitelist = _gesture_whitelist(cfg["gesture_whitelist"])
        if "gesture_hold_s" in cfg:
            self._gesture_hold_s = float(cfg["gesture_hold_s"])
        if "gesture_release_s" in cfg:
            self._gesture_release_s = float(cfg["gesture_release_s"])
        if "gesture_cooldown_s" in cfg:
            self._gesture_cooldown_s = float(cfg["gesture_cooldown_s"])
        if "gesture_min_score" in cfg:
            self._gesture_min_score = float(cfg["gesture_min_score"])
        if "hands" in cfg:
            self._hands = _hands_enabled(cfg["hands"])
        if "hand_interval_s" in cfg:
            self._hand_interval_s = float(cfg["hand_interval_s"])
        if "hand_max_rois" in cfg:
            self._hand_max_rois = int(cfg["hand_max_rois"])
        if "hand_min_forearm_px" in cfg:
            self._hand_min_forearm_px = float(cfg["hand_min_forearm_px"])
        if "hand_hold_s" in cfg:
            self._hand_hold_s = float(cfg["hand_hold_s"])
        if "hand_confidence" in cfg:
            self._hand_confidence = float(cfg["hand_confidence"])
        if "publish_hand_keypoints" in cfg:
            self._publish_hand_keypoints = _keypoint_level(
                cfg["publish_hand_keypoints"])
        if "action_window_s" in cfg:
            self._action_window_s = float(cfg["action_window_s"])
        if "action_backend" in cfg:
            self._action_backend = self._migrate_backend(str(cfg["action_backend"]))
        if "action_min_score" in cfg:
            self._action_min_score = float(cfg["action_min_score"])
        if "prenorm_mode" in cfg:
            self._prenorm_mode = str(cfg["prenorm_mode"])
        if "min_motion" in cfg:
            self._min_motion = float(cfg["min_motion"])
        if "action_modality" in cfg:
            self._action_modality = str(cfg["action_modality"])
        if "strict_vocabulary" in cfg:
            self._strict_vocabulary = bool(cfg["strict_vocabulary"])
        if "tracker_timeout_s" in cfg:
            self._tracker_timeout_s = float(cfg["tracker_timeout_s"])
        if "label_hold" in cfg:
            self._label_hold = int(cfg["label_hold"])
        if "activity_interval_s" in cfg:
            self._activity_interval_s = float(cfg["activity_interval_s"])
        if "activity_idle_flush_s" in cfg:
            self._activity_idle_flush_s = max(0.0, float(
                cfg["activity_idle_flush_s"] or 0.0))
        if "activity_segment_pause_s" in cfg:
            self._activity_segment_pause_s = max(0.0, float(
                cfg["activity_segment_pause_s"] or 0.0))
        if "activity_stall_backfill_s" in cfg:
            self._activity_stall_backfill_s = max(0.0, float(
                cfg["activity_stall_backfill_s"] or 0.0))
        if "activity_mode" in cfg:
            self._activity_mode = str(cfg["activity_mode"])
        for key in _THRESHOLD_KEYS:
            if key in cfg:
                self._plugin_cfg[key] = cfg[key]
        return {"status": "configured", "config": cfg}
