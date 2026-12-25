"""The VLA card — one card, a pluggable provider, and whatever it is wired to.

Two axes, kept orthogonal on purpose, because changing the model and changing
the robot are unrelated events and a design that couples them needs an edit per
(model × robot) pair:

  **provider** — which model, and where it runs. Discovered from
  `providers/`, never enumerated here (see providers/__init__.py).

  **embodiment** — which robot. Not configured at all: the card drives whatever
  is connected to its output on the canvas. agent-core asks that card for its
  action space and hands it here as `control_interface` on `start`, the same way
  `canvas_binding.py` decides which MCPs the agent may reach. There is no
  `embodiment: "g1_dex1"` string to get wrong, and no URDF to misread as an
  action interface.

The card's own job is small: negotiate once, then pace a chunk out one command
at a time onto a `control/*` topic. Everything that keeps an arm safe lives in
the driver — `ControlSink` checks each command, holds on silence, and stops on
force. That split is deliberate: this process can crash, be OOM-killed, or lose
its network, and none of those must be what stops the robot.

Design: phanthymotus/docs/vla-integration.md
"""

from __future__ import annotations

from copy import deepcopy
import inspect
import json
import logging
import math
import sys
import threading
import time
from unicodedata import category
from uuid import uuid4

from ..camera_bindings import resolve_cameras
from . import negotiate
from .inference_worker import SingleFlight
from .message import build as build_message
from .providers import discover

log = logging.getLogger(__name__)

DEFAULT_TOPIC = "/actucore/vla/cmd"
_PROBE_CONFIG_KEYS = ("endpoint", "api_key", "cloud_model_name")
_PROBE_TTL_S = 30
_PROBE_ERROR = "模型能力探测失败，请检查已保存的模型配置后重试。"
# Which topic format to publish. Only the ones a driver can consume today; the
# card refuses anything else rather than publishing into a void.
# **这些串必须和驱动卡片 `topic_in[].format` 里写的**逐字相同**。** 画布连线按
# 严格字符串相等匹配端口（`agent-core/web/js/canvas.js`：
# `inPort.dataset.format === _draggingConn.format`），不相等时拖放被**静默拒绝**
# —— 没有提示、没有日志，看起来就像画布坏了。真机上就是这么发现的：`vla` 的输出
# 口怎么都连不到 `servo_eef` 的输入口。
FORMATS = {"joint_position": "control/joint",
           "joint_velocity": "control/joint-velocity",
           "joint_torque": "control/joint-torque",
           "twist": "control/velocity",
           # **不是 `control/waypoint`。** 那个在 agent-core 的格式表里是**导航**
           # 语义（`waypoint` / `navigate_to` / `goto`，见 `api/mcp_manage.py`）
           # —— 「去那个地方」，不是「把手放到这个位姿」。用它会让一张导航卡片
           # 和一张手臂卡片在画布上可以互换着连，而那两件事没有任何共同点。
           #
           # `control/eef` 是驱动侧一直在用的那个（`unitree/g1/servo_eef.py`），
           # 这里此前和它对不上，于是这条链路在画布上根本连不起来。
           "eef_pose": "control/eef"}


def _sensor_qos():
    """订阅观测用的 QoS。**必须是 BEST_EFFORT。**

    这个项目里每一个传感器发布者都是 BEST_EFFORT（驱动的相机、状态、雷达，以及这
    张卡片自己的指令发布器 —— 见 `_open_publisher`，那里还写了注释说明为什么）。
    而 rclpy 的默认 profile 是 **RELIABLE**，一个 RELIABLE 的订阅者**收不到**
    BEST_EFFORT 的发布者：DDS 认定 QoS 不兼容，直接不建立匹配。

    真机实测（G1，2026-09-21）这条路此前是断的，而且断得完全静默：

        [WARN] [actucore_vla]: New publisher discovered on topic
        '/ubuntu/camera/rgb', offering incompatible QoS. No messages will be
        received from it. Last incompatible policy: RELIABILITY

    那条警告只到 ROS 的 stderr，卡片自己报 `state: running`、`error: ""`、
    `published: 0`。也就是说 **`vla_cloud` 与 `smolvla` 两个 provider 在任何一台
    真机上都从来拿不到观测** —— 协商通过、模型加载、定时器在跑，一条指令都不发。

    测试没抓到它，是因为 `_bind_inputs` 的用例用的是假 node（没有真的 QoS 匹配），
    而 `mock` provider 根本不需要输入 —— 两条路都绕开了唯一会暴露它的地方。

    反方向是安全的：BEST_EFFORT 的订阅者可以收 RELIABLE 的发布者。所以这里取
    BEST_EFFORT 不是"迁就传感器"，它在两种发布者下都成立。
    """
    from rclpy.qos import (DurabilityPolicy, HistoryPolicy, QoSProfile,
                           ReliabilityPolicy)

    return QoSProfile(
        reliability=ReliabilityPolicy.BEST_EFFORT,
        history=HistoryPolicy.KEEP_LAST,
        # 深度 1：排队的观测就是过期的观测，策略要的是"此刻"。
        depth=1,
        durability=DurabilityPolicy.VOLATILE,
    )


def _receipt_qos(node, topic):
    from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy

    reliability = ReliabilityPolicy.BEST_EFFORT
    try:
        publishers = node.get_publishers_info_by_topic(topic)
        if publishers and all(p.qos_profile.reliability == ReliabilityPolicy.RELIABLE for p in publishers):
            reliability = ReliabilityPolicy.RELIABLE
    except Exception:  # Older graph APIs or unknown offers must stay compatible.
        pass
    return QoSProfile(reliability=reliability, history=HistoryPolicy.KEEP_LAST,
                      depth=10, durability=DurabilityPolicy.VOLATILE)


def _model_label(provider_name: str, capabilities: dict) -> str:
    """Which model, in the words an operator can act on.

    `capabilities['model']` is whatever the provider chose to call itself — a
    checkpoint path for the real ones, `mock-sine@4s` for the mock. Falls back to
    the provider name, which is at least the thing named in the card's config.
    """
    model = str((capabilities or {}).get("model") or "")
    if not model:
        return str(provider_name)
    # A checkpoint path usually already begins with the model family, and
    # `smolvla:smolvla/ckpt-9000` reads like a bug in the error message.
    if model.startswith(str(provider_name)):
        return model
    return f"{provider_name}:{model}"


def _downstream_label(descriptor: dict) -> str:
    """Which card, in the words an operator can act on.

    The descriptor carries no card id, so identity has to come from what it
    describes: the control mode, the joint count, and the first joint's name.
    That last one is what actually distinguishes two arms on the same robot —
    "26 关节" is ambiguous where "从 left_shoulder_pitch 起" is not.
    """
    descriptor = descriptor or {}
    mode = descriptor.get("mode") or "?"
    dof = descriptor.get("dof")
    names = descriptor.get("joint_names") or []
    label = f"{mode}/{dof if dof is not None else '?'} 关节"
    if names:
        label += f"（从 {names[0]} 起）"
    return label


class Observation:
    """一帧观测。字段名就是 provider 协议里的那几个。

    刻意做成普通容器而不是 dataclass：provider 用 getattr 读它，云端那个也用
    同样的字段名往 motus.vla/1 的 payload 里塞，两边都不该依赖这里的类型。
    """

    __slots__ = ("images", "state", "eef_state", "prompt", "t_capture_ms", "obs_stamps_ns", "named_cameras",
                 "received_mono", "depth_bytes")

    def __init__(self, images=None, state=None, prompt="", t_capture_ms=0,
                 eef_state=None, obs_stamps_ns=None, named_cameras=False, received_mono=None, depth_bytes=None):
        self.images = images or {}
        self.depth_bytes = depth_bytes
        self.state = state
        # 机器人当前的末端位姿，标准布局。和 `state` 是两件事：`state` 的宽度和
        # 含义由 checkpoint 决定，这个由协议定义，只服务于把模型的末端**增量**
        # 转成绝对位姿。见 motus.vla/1 的 `eef_state`。
        self.eef_state = eef_state
        self.prompt = prompt
        self.t_capture_ms = int(t_capture_ms or 0)
        self.obs_stamps_ns = obs_stamps_ns
        self.named_cameras = named_cameras
        self.received_mono = received_mono


class VLAPlugin:
    PREFIX = "vla"        # no underscore — dispatch routes on partition("_")
    SOURCE = "mcp__actucore__vla"

    def __init__(self, plugin_cfg: dict, executor, namespace: str = ""):
        self._cfg = dict(plugin_cfg or {})
        self._executor = executor
        self._namespace = (namespace or "").strip("/")
        self._topic = self._cfg.get("topic") or DEFAULT_TOPIC
        # 见 configSchema 里的 `action_space`。协商之后 `_format()` 改看
        # descriptor，这个值只决定**连线时**那个端口长什么样。
        self._out_mode = str(self._cfg.get("action_space") or "joint_position")

        # start/stop/config arrive on separate threads (ThreadingHTTPServer).
        # The lock guards bookkeeping only — never a provider construction, an
        # inference, or a node start/stop, or a stop would queue behind the
        # start it is meant to cancel.
        self._lock = threading.RLock()
        self._provider = None
        self._descriptor: dict = {}
        self._capabilities: dict = {}
        self._capability_probe_cache = None
        self._capability_probe_token = None
        self._node = None
        self._publisher = None
        self._timer = None
        self._running = False
        self._worker = SingleFlight()  # lives across stop/start; a stuck infer still owns its slot
        self._inflight_provider = None
        self._provider_ready = True
        self._job = None
        self._infer_ewma_s = None
        self._prefetches = 0
        self._wire_token = None
        self._request_timeout_ms = 5000
        self._generation = 0
        self._session_id = None
        self._sync = None
        self._chunk_id = 0
        self._chunk_observation = None
        self._chunk_expiry = 0.
        self._last_stamp_ms = 0
        # Provider construction is where a local checkpoint is *downloaded*, and
        # that runs inside `start` — several gigabytes on a cold /models. Without
        # this flag `_state()` answered "idle" for the whole of it, because
        # `_running` is only set afterwards: the card looked stopped while it was
        # in fact doing the longest thing it ever does.
        self._starting = False
        self._stopping = False
        self._load_status = ""
        self._task = ""
        self._execution_armed = False
        # Paused by `pause` or `interrupt`; both stop emitting, and the chunk
        # state above is what tells them apart. See `_halt`.
        self._paused = False

        # 观测。独立的锁：图像和状态回调来自 ROS 执行器线程，而 _tick 在定时器
        # 线程上读它们；和 _lock 共用会让发布排在一帧图像的解码后面。
        self._obs_lock = threading.RLock()
        self._images: dict = {}
        self._image_ms: dict = {}
        self._image_ns: dict = {}
        self._image_mono: dict = {}
        self._state_ns = None
        self._state_mono = None
        self._proprio = None
        self._eef = None
        self._state_ms = 0
        self._binding = None
        self._rate_hz = 30.0
        self._ttl_ms = 100
        self._seq = 0
        self._chunk: list = []
        self._chunk_index = 0
        self._chunk_obs_ms = 0
        self._last_error = ""
        # 观测从哪一刻开始一直不来。0 表示不饿着。见 _report_starvation。
        self._starved_since = 0.0
        self._published = 0

    # ── tools ────────────────────────────────────────────────────────────────

    def get_tools(self) -> list:
        providers = discover()
        available = sorted(providers)
        # Each provider declares what kind of model name it takes, so the form
        # can offer the right control instead of one field pretending to serve
        # all three. Adding a provider is still adding a file.
        def _wanting(kind):
            return sorted(n for n, factory in providers.items()
                          if getattr(factory, "MODEL_NAMES", None) == kind)
        staged_providers = _wanting("staged")
        remote_providers = _wanting("remote")
        local_models = sorted(self._cfg.get("models") or {})
        default_model = self._cfg.get("model_name") or (
            local_models[0] if local_models else "")
        return [{
            "name": "vla",
            "type": "processor",
            "multiInstance": False,
            "description": "根据自然语言指令和视觉观测执行抓取、放置等物体操作，向已连接的驱动卡发送动作流。",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "action": {"type": "string",
                               "enum": ["start", "stop", "execute", "interrupt",
                                        "pause", "resume", "reset_sync", "info", "config"]},
                    "confirm_stopped": {"type": "boolean",
                                        "description": "仅用于 reset_sync：操作员确认下游设备已停稳且不会继续执行旧块，"
                                                       "须显式传 true。只清本卡租约，不停止设备或自动恢复。"},
                    "task": {"type": "string", "description": "自然语言指令"},
                    "probe": {"type": "boolean", "description": "info 时探测已保存的云端或本地模型能力"},
                    "refresh": {"type": "boolean", "description": "与 probe 一起使用，忽略探测缓存"},
                    # Handed over by agent-core from the card wired downstream.
                    # Not operator-editable: it is a reading of the other card,
                    # and a hand-typed copy is a copy that goes stale.
                    "control_interface": {"type": "object"},
                    "input_bindings": {"type": "array", "items": {"type": "object"}},
                },
                "required": ["action"],
                # Long-running and cancellable, but never "complete": a policy
                # runs until stopped. Declaring x-completion would hold an ACP
                # pending open for the life of the card and block every other
                # actuator behind the barrier.
                # This list is the model's entire reach: agent-core splits a
                # tool into one LLM-callable function per entry (mcp_client.py
                # `_to_openai_schema`), so an action absent here is callable by
                # the canvas and not by the model. `start`/`stop` are absent
                # deliberately — they belong to the project lifecycle, and
                # `start` needs the downstream `control_interface`, which only
                # agent-core can supply. A model that stopped this card could
                # not start it again. reset_sync is also operator-only.
                #
                # The three that are here are the levers over a policy that is
                # already running, and the two halts are genuinely different
                # because this card emits *chunks* — a plan several steps into
                # the future:
                #
                #   pause      stop emitting, keep the chunk. Resume continues
                #              the plan the policy already made.
                #   interrupt  stop emitting and throw the chunk away. Resume
                #              re-infers from the world as it is now.
                #
                # That distinction is the whole reason both exist. "Hold on a
                # second" and "no, stop, that is wrong" are different
                # instructions, and carrying out the second by replaying a plan
                # made before the objection would be the wrong answer.
                "x-action-params": {
                    "execute": {"params": ["task"], "required": ["task"],
                                "description": "卡片就绪后直接调用 execute(task=...) 开始或切换任务。"
                                               "用自然语言描述动作，保留用户指定的目标物和目标位置。"},
                    "pause": {"params": [],
                              "description": "暂停执行。连续模式暂存已开始块的剩余步骤；"
                                             "同步模式丢弃未发送步骤，等待真实终态"},
                    "interrupt": {"params": [],
                                  "description": "立即停止并丢弃已规划的动作块；"
                                                 "resume 会基于当前情况重新推理"},
                    "resume": {"params": [], "description": "继续执行"},
                },
                "x-hooks": {"on_interrupt_all": {"action": "interrupt"},
                            "on_interrupt_motion": {"action": "interrupt"}},
                "x-is-dangerous": True,
                "x-resource": self._resources(),
            },
            "configSchema": {
                "type": "object",
                "properties": {
                    "execution_mode": {"type": "string", "enum": ["continuous", "sync_chunk"],
                                       "default": "continuous", "scope": "instance"},
                    "sync_chunk": {"type": "object", "scope": "instance", "additionalProperties": False,
                                   "x-show-when": {"execution_mode": ["sync_chunk"]},
                                   "properties": {
                                       "max_infer_wait_ms": {"type": "integer", "minimum": 1},
                                       "max_state_drift": {"type": "array", "items": {"type": "number", "minimum": 0}},
                                       "max_exec_steps": {"type": "integer", "minimum": 1},
                                       "exec_steps": {"type": "integer", "minimum": 1},
                                       "chunk_deadline_ms": {"type": "integer", "minimum": 1},
                                   }, "required": ["max_infer_wait_ms", "max_state_drift", "max_exec_steps",
                                                   "chunk_deadline_ms"]},
                    "task": {"type": "string", "scope": "instance", "default": "",
                              "title": "默认任务指令",
                              "description": "默认自然语言指令（启动后保持待命，点击执行/execute 时默认使用）"},
                    "camera_map": {"type": "object", "scope": "instance", "default": {},
                                   "description": "按实际输入 topic 配置 camera_id、role、cam_key"},
                    # Built from what was discovered, not written down — adding
                    # a provider file is the whole of adding a provider.
                    "provider": {"type": "string", "enum": available,
                                 "default": "mock" if "mock" in available else
                                 (available[0] if available else ""),
                                 "scope": "shared"},
                    # **连线之前，这张卡片不知道它会发什么空间的指令。**
                    #
                    # 画布按严格字符串相等匹配端口，而连线发生在 start 之前 ——
                    # 那时还没有 descriptor，`_format()` 只能退到默认的
                    # `control/joint`。于是一张末端位姿的驱动卡片（`control/eef`）
                    # **永远连不上**：要拿到 descriptor 得先连，要连得先有
                    # descriptor。真机实测就卡在这儿，而且是静默的——拖放没反应，
                    # 没提示也没日志。
                    #
                    # 解法和 `_resources()` 那条一样：配置先顶上，协商之后被真值
                    # 替换。填错不会静默——`negotiate.check` 比 `control_mode` 和
                    # descriptor 的 `mode`，对不上就拒绝启动并报出是哪两个。
                    "action_space": {"type": "string", "enum": sorted(FORMATS),
                                     "default": "joint_position",
                                     "scope": "shared"},
                    # Which checkpoint. For a local provider this selects one
                    # of the staged models under `models:`; for vla_cloud it is
                    # the name the server knows it by. One field either way —
                    # the question "which model" is the same question, and
                    # splitting it would give the same thing two names.
                    #
                    # The published checkpoints keep their upstream names
                    # (`smolvla_base`); a version fine-tuned for a particular
                    # robot gets a name that says so (`smolvla_tianyi`,
                    # `smolvla_q5`), because the action space it fits is the
                    # thing an operator has to get right.
                    # Two fields, not one, because they are two different
                    # controls and the form cannot switch a field between them:
                    # `enum` renders as a <select>, so a single field carrying
                    # the staged names would leave an operator on vla_cloud
                    # unable to type the name their server knows. That is worse
                    # than the cosmetic problem it would have solved.
                    #
                    # No `description`/`title` on either: the form renders
                    # `title || description || key` as the label with no separate
                    # hint element, so prose here replaces the field name rather
                    # than accompanying it. The explanation lives in config.yaml.
                    "model_name": {"type": "string", "default": default_model,
                                   "scope": "shared",
                                   "x-show-when": {"provider": staged_providers},
                                   **({"enum": local_models} if local_models else {})},
                    # Which dataset's statistics un-normalise the action.
                    #
                    # Only a **pretrained base** needs this, and only because its
                    # statistics are grouped per dataset (`smolvla_base` carries
                    # so100 / so100-blue / so100-red) while the pipeline looks up
                    # plain `action`. A miss is not an error in LeRobot — the step
                    # passes the tensor through — so leaving it unset used to mean
                    # the card emitted the policy's normalised space, ≈ ±1, into a
                    # descriptor that reads degrees. The provider now refuses to
                    # load instead, and this field is where the answer goes.
                    #
                    # Free text rather than `enum`: the groups live inside the
                    # checkpoint and are only known once it is read, and an empty
                    # <select> would be worse than a box you can type into. The
                    # provider validates it and lists the real groups when it is
                    # wrong.
                    #
                    # A checkpoint fine-tuned on one robot keys its statistics
                    # `action` and needs nothing here.
                    "unnorm_key": {"type": "string", "scope": "shared",
                                   "x-show-when": {"provider": staged_providers}},
                    # Only vla_cloud has anywhere to send a request. Hiding
                    # these for a local provider is not cosmetic: a filled-in
                    # endpoint beside `provider: smolvla` reads as configured
                    # and is ignored, which is the kind of thing an operator
                    # spends an afternoon on.
                    #
                    # 顺序就是表单里的顺序（sidebar.js 遍历 Object.entries），并且是
                    # **填写的顺序**：先有服务器，才有它认得的 key，才谈得上问它有哪些
                    # 模型名。`cloud_model_name` 一度排在最前，于是表单第一个问的是一个
                    # 只有服务器知道答案的名字。
                     "endpoint": {"type": "string", "scope": "shared", "x-sensitive": True,
                                 "x-show-when": {"provider": remote_providers}},
                     "api_key": {"type": "string", "scope": "shared", "format": "password", "x-sensitive": True,
                                "x-show-when": {"provider": remote_providers}},
                    "cloud_model_name": {"type": "string", "scope": "shared",
                                         "x-show-when": {"provider": remote_providers}},
                    "timeout_ms": {"type": "number", "default": 500,
                                   "description": "云端 HTTP 超时（毫秒），跨机云端建议 >=5000 毫秒；"
                                                  "同步推理使用协商后的 max_infer_wait_ms，健康探测最多等待 500 毫秒。",
                                   "scope": "shared",
                                   "x-show-when": {"provider": remote_providers}},
                    "upload_max_width": {"type": "integer", "scope": "shared", "default": 0,
                                         "minimum": 0, "maximum": 4096,
                                         "description": "RGB 上传最大宽度（像素），0 不缩放。",
                                         "x-show-when": {"provider": remote_providers}},
                    "upload_jpeg_quality": {"type": "integer", "scope": "shared", "default": 0,
                                            "minimum": 0, "maximum": 95,
                                            "description": "RGB 上传 JPEG 质量，0 不主动重编码，缩放时默认 75。",
                                            "x-show-when": {"provider": remote_providers}},
                    "topic": {"type": "string", "default": DEFAULT_TOPIC,
                              "scope": "instance"},
                    "rate_hz": {"type": "number", "scope": "instance"},
                    "priority": {"type": "integer", "default": 50,
                                 "scope": "instance"},
                },
                "required": [],
            },
            # `topic` is declared, not left to be discovered after start —
            # every other card in the project does this and this one did not.
            #
            # agent-core resolves a consumer's `input_topic` from its source's
            # *running* `info()`, falling back to the connection's persisted
            # `fromTopic` and then to this declaration. A card that names no
            # topic until it starts leaves all three empty, so the moment this
            # card fails to start — for any reason — the card downstream fails
            # too, with "连线缺少 topic"， which reads like a wiring problem on a
            # canvas that is wired correctly. Seen on Tianyi.
            #
            # There is nothing to discover anyway: the topic comes from config
            # and is known here. It also makes the feedback wiring
            # (vla → servo → vla) resolvable, since in a cycle neither card can
            # learn its input from a source that has already started.
            "topic_out": [{"topic": self._topic, "format": self._format(),
                           "desc": "motus.control/1 命令流"}],
            # 观测。连哪几路由 provider 的 capabilities() 说了算 —— mock 声明
            # n_cameras=0/needs_state=false，开环，不连也能跑；smolvla 两样都要，
            # 缺了会在启动时被拒绝，而不是跑起来空转。见 _bind_inputs。
            "topic_in": [
                {"format": "image/jpeg", "desc": "主视角相机"},
                {"format": "state/joint", "desc": "本体状态（接驱动命令卡片的状态输出）"},
                {"format": "image/png", "desc": "PNG 相机输入"},
                {"format": "image/depth-zlib", "desc": "深度相机输入"},
            ],
        }]

    def dispatch(self, name: str, args: dict):
        action = args.get("action") or name
        if action == "start":
            return self._start(args)
        if action == "stop":
            return self._stop()
        if action == "execute":
            return self._execute(args)
        if action == "pause":
            return self._halt(drop_chunk=False)
        if action == "interrupt":
            return self._halt(drop_chunk=True)
        if action == "resume":
            return self._resume()
        if action == "reset_sync":
            return self._reset_sync(args)
        if action == "info":
            return self._info(probe=bool(args.get("probe")), refresh=bool(args.get("refresh")))
        if action == "config":
            return self._config(args)
        return None

    # ── lifecycle ────────────────────────────────────────────────────────────

    def start(self):
        """Bundle lifecycle. Deliberately inert — same rule as the driver card.

        A policy must not resume because a container restarted. It starts when
        someone wires it and asks.
        """

    def stop(self):
        self._stop()

    # ── actions ──────────────────────────────────────────────────────────────

    def _start(self, args: dict):
        with self._lock:
            if self._running or self._starting or self._stopping:
                return self._error("already running or changing VLA lifecycle")
            token = self._wire_token = object()
            self._starting = True
        try:
            return self._start_reserved(args, token)
        finally:
            with self._lock:
                self._starting = False
                self._load_status = ""
                if not self._running and self._wire_token is token:
                    self._wire_token = None

    def _start_reserved(self, args, token):
        descriptor = args.get("control_interface") or {}
        if not isinstance(descriptor, dict) or not descriptor:
            return self._error(
                "没有拿到下游动作空间 —— 请把本卡片的输出连到一张驱动命令卡片"
                "（control/* 端口），agent-core 会在启动时把它的 descriptor 传过来")

        provider_name = self._cfg.get("provider") or "mock"
        providers = discover()
        if provider_name not in providers:
            detail = discover.errors.get(provider_name)
            return self._error(
                f"provider {provider_name!r} 不可用"
                + (f"：{detail}" if detail else f"，可用的有 {sorted(providers)}"))

        # Deliberately outside `_lock` — the comment on that lock says it guards
        # bookkeeping only, never a provider construction, or a stop would queue
        # behind the download it is meant to cancel.
        self._load_status = ""
        provider = None
        try:
            provider = providers[provider_name](
                descriptor, self._cfg,
                on_status=lambda text: setattr(self, "_load_status", text))
            capabilities = provider.capabilities()
        except Exception as error:      # noqa: BLE001
            self._close(provider)
            return self._error(f"provider {provider_name} 初始化失败：{error}")

        problems = negotiate.check(capabilities, descriptor)
        if problems:
            self._close(provider)
            # Refused rather than started and left to fail per command: at
            # 30 Hz the second outcome is a stopped robot with no reason given.
            #
            # Named, because "模型输出 6 维动作，下游只接受 26 维" tells an operator
            # what disagrees but not *who* — and a robot runs several cards. On
            # Tianyi this exact message appeared twice with no way to tell which
            # checkpoint was wired to which arm without opening the canvas.
            return self._error(
                f"模型与下游动作空间不匹配 —— "
                f"模型 {_model_label(provider_name, capabilities)}，"
                f"下游 {_downstream_label(descriptor)}："
                + "；".join(problems))

        mode = descriptor.get("mode")
        if mode not in FORMATS:
            self._close(provider)
            return self._error(f"下游 mode {mode!r} 还没有对应的 topic 格式")

        rate = negotiate.effective_rate(capabilities, descriptor,
                                        self._cfg.get("rate_hz"))
        try:
            options = negotiate.sync_options(self._cfg, capabilities, descriptor)
            if options:
                from .sync_chunk import SyncGate

                configure = getattr(provider, "configure_infer_timeout", None)
                if callable(configure):
                    configure(options["max_infer_wait_ms"])
        except Exception as error:  # invalid mode/descriptor or the provider refused the budget
            self._close(provider)
            return self._error(f"sync_chunk: {error}")
        with self._lock:
            cancelled = self._wire_token is not token
            # A stop/restart resets subscriptions, not an unconfirmed physical lease.
            old_gate = self._sync
            outstanding = old_gate is not None and old_gate.active is not None
            same_gate = old_gate is not None and old_gate.options == options and self._descriptor == descriptor
            conflict = outstanding and not same_gate
            if not cancelled and not conflict:
                self._sync = old_gate if same_gate else (SyncGate(options, self.SOURCE) if options else None)
                self._session_id = uuid4().hex
                self._generation += 1
                self._chunk_id = 0
                self._descriptor = descriptor
                self._rate_hz = rate
                self._ttl_ms = negotiate.ttl_ms(rate, descriptor)
        if cancelled or conflict:
            self._close(provider)
            return self._error("start cancelled" if cancelled else "old sync lease has no matching terminal")

        # The descriptor, not a constructed URL/name, is the source of feedback routes.
        inputs = list(args.get("input_topics") or [])
        single = args.get("input_topic")
        if single and single not in inputs:
            inputs.insert(0, single)
        if not inputs and isinstance(args.get('input_bindings'), list):
            inputs = [w.get('topic') for w in args['input_bindings'] if isinstance(w, dict)]
        try:
            self._open_publisher(mode)
            if options:
                self._bind_feedback(self._node, inputs, options, token)
            binding, problem = self._bind_inputs(self._node, inputs, capabilities, args.get("input_bindings"), token=token)
            if problem:
                raise ValueError(problem)
            if options and not binding["state"]:
                raise ValueError("sync_chunk needs the canvas's measured state/joint input")
            probe = getattr(provider, "start_health_probe", None)
            if callable(probe):
                probe()
            with self._lock:
                if self._wire_token is not token:
                    raise RuntimeError("start cancelled")
                if self._sync is not None:
                    self._sync.rearm()
                self._clear_observation()
                self._binding = binding
                request_ms = self._cfg.get("timeout_ms") if provider_name == "vla_cloud" else None
                default_ms = 500 if provider_name == "vla_cloud" else 5000
                self._request_timeout_ms = (options["max_infer_wait_ms"] if options else
                                            request_ms if self._finite(request_ms) and request_ms > 0 else default_ms)
                self._provider_ready = not callable(probe) and capabilities.get("ready", True) is not False
                self._capabilities = capabilities
                task, default = args.get("task"), self._cfg.get("task")
                self._task = (task.strip() if isinstance(task, str) else
                              default.strip() if isinstance(default, str) else "")
                self._clear_chunk()
                self._execution_armed = False
                self._paused = True
                self._published = 0
                self._infer_ewma_s = None
                self._prefetches = 0
                self._last_error = ""
                self._starved_since = 0.0
                self._provider = provider
                self._running = True
                # All callbacks are constructed and token-guarded before attach.
                self._attach_node()
        except Exception as error:  # noqa: BLE001
            with self._lock:
                self._running = False
                self._provider = None
            self._close_node()
            self._close(provider)
            return self._error(f"publisher 启动失败：{error}")

        log.info("vla started: provider=%s topic=%s %.1f Hz ttl=%d ms task=%r",
                 provider_name, self._topic, rate, self._ttl_ms, self._task)
        result = {"state": self._state(), "topic": self._topic, "rate_hz": rate,
                  "ttl_ms": self._ttl_ms, "provider": provider_name,
                  "capabilities": capabilities, "execution_mode": "sync_chunk" if options else "continuous",
                  "session_id": self._session_id, "generation": self._generation}
        if result["state"] == "loading":
            # agent-core keeps the card visibly starting and polls info() until
            # it settles. Reporting ready here is how an operator ends up with a
            # card that claims ready seconds before it can act.
            result["message"] = "模型加载中，就绪后进入待命状态，请调用 execute 开始执行"
        elif result["state"] == "paused":
            result["message"] = "已就绪待命，请调用 execute 开始执行"
        return result

    def _execute(self, args: dict):
        """下达指令。这是模型对这张卡唯一的输入口。

        换指令**必然丢掉在飞的动作块**。块是为上一条指令算出来的一段未来计划；
        留着它执行，等于拿旧指令的计划去做新指令，而且前几十毫秒的动作会看起来
        完全合理 —— 这正是最难发现的那种错。所以这里走的是 interrupt 那条路，
        不是 pause。

        同时解除暂停：说"去把杯子递给我"的人，意思不会是"记下但先别动"。
        """
        with self._lock:
            task = args.get("task")
            if task is None:
                task = self._task or self._cfg.get("task")
            task = task.strip() if isinstance(task, str) else ""
            if not task:
                return self._error("execute 需要 task —— 一句自然语言指令")
            if not self._running:
                return {"state": "idle",
                        "message": "卡片未在运行，请先在画布上启动"}
            self._sync_expiry(self._wall_ms(), time.monotonic())
            if self._sync is not None and self._sync.blocked:
                self._paused = True
                return {"state": "error", "sync_phase": self._sync.phase,
                        "task": task, "topic": self._topic,
                        "message": "sync_chunk is blocked; require verified terminal and explicit restart "
                                   "or reset_sync(confirm_stopped=true)"}
            self._task = task
            self._invalidate(drop_chunk=True)
            self._execution_armed = True
            self._paused = False
        escaped = task.encode("unicode_escape").decode("ascii")
        preview = escaped[:200] + ("..." if len(escaped) > 200 else "")
        log.info("vla execute: task_len=%d task=%s", len(task), preview)
        return {"state": self._state(), "task": task, "topic": self._topic}

    def _halt(self, *, drop_chunk: bool):
        """`pause` (keep the plan) and `interrupt` (throw it away).

        Both stop emitting immediately. Neither unsubscribes or tears the card
        down: the receiving driver's watchdog sees the silence and holds the
        arm within `watchdog_ms`, which is the correct resting state, and the
        project's view of what is running stays true.

        The difference is what `resume` then does, and it matters because this
        card emits a chunk — a plan made some steps ago. Resuming a *pause*
        replays the rest of that plan, which is right for "hold on". Resuming
        an *interrupt* re-infers, which is right for "no, that is wrong":
        replaying a plan made before the objection is exactly what the
        objection was about.
        """
        with self._lock:
            if not self._running:
                return {"state": "idle", "message": "卡片未在运行"}
            self._paused = True
            self._invalidate(drop_chunk=drop_chunk)
        return {"state": "interrupted" if drop_chunk else "paused",
                "topic": self._topic,
                "chunk_pending": 0 if drop_chunk
                                 else max(0, len(self._chunk) - self._chunk_index)}

    def _resume(self):
        with self._lock:
            if not self._running:
                return {"state": "idle", "message": "卡片未在运行"}
            self._sync_expiry(self._wall_ms(), time.monotonic())
            if self._sync is not None and self._sync.blocked:
                return {"state": "error", "sync_phase": self._sync.phase,
                        "message": "sync_chunk is blocked; require verified terminal and explicit restart"}
            if not self._execution_armed or not self._task.strip():
                return self._error("resume 需要先通过 execute 下达非空 task 指令")
            self._paused = False
        return {"state": "running", "topic": self._topic}

    def _reset_sync(self, args):
        if args.get("confirm_stopped") is not True:
            return {"state": "error", "message": "reset_sync requires confirm_stopped=true (boolean)"}
        with self._lock:
            if self._starting or self._stopping or (self._running and not self._paused):
                return {"state": "error", "message": "reset_sync requires a stopped or paused card"}
            if self._sync is None:
                return {"state": "error", "message": "reset_sync requires a negotiated sync_chunk card"}
            self._worker.poll()  # Idle cards have no timer to reap an exited inference thread.
            if self._inflight_provider is not None or self._worker.busy:
                return {"state": "error", "message": "reset_sync requires the inference worker to exit"}
            self._invalidate(drop_chunk=True)
            self._sync.reset_after_confirmed_stop(self._wall_ms(), time.monotonic())
            self._clear_observation()
            self._chunk_obs_ms, self._chunk_expiry = 0, 0.
            self._last_error = ""
            self._starved_since = 0.
            return {"state": "paused" if self._running else "idle", "generation": self._generation,
                    "sync_phase": self._sync.phase}

    def _clear_observation(self):
        with self._obs_lock:
            self._images.clear()
            self._image_ms.clear()
            self._image_ns.clear()
            self._image_mono.clear()
            self._proprio = self._eef = self._state_ns = self._state_mono = None
            self._state_ms = 0

    def _clear_chunk(self):
        self._chunk = []
        self._chunk_index = 0
        self._chunk_observation = None

    def _invalidate(self, *, drop_chunk):
        self._generation += 1
        self._job = None  # physical worker remains occupied until it really exits
        if self._sync is not None:
            self._sync.invalidate()
        # Only the unsent tail of an already consumed continuous plan survives pause.
        if drop_chunk or self._sync is not None or self._chunk_index == 0:
            self._clear_chunk()
        else:
            self._chunk_observation = None  # Resume must finish the retained tail without replacing it.

    def _stop(self):
        with self._lock:
            if self._stopping:
                return {"state": "idle"}
            self._execution_armed = False
            self._invalidate(drop_chunk=True)
            self._infer_ewma_s = None
            self._prefetches = 0
            self._wire_token = None
            if self._starting and not self._running:
                return {"state": "idle"}  # the start owner tears down its unregistered node
            self._stopping = True
            node, self._node = self._node, None
            timer, self._timer = self._timer, None
            provider, self._provider = self._provider, None
            was_running, self._running = self._running, False
            self._publisher = None
            if provider is self._inflight_provider:
                provider = None  # the worker closes it after unwinding the provider call

        if timer is not None and node is not None:
            try:
                node.destroy_timer(timer)
            except Exception:           # noqa: BLE001 — teardown is best effort
                pass
        try:
            if node is not None:
                try:
                    if self._executor is not None:
                        self._executor.remove_node(node)
                finally:
                    destroy = getattr(node, "destroy_node", None)
                    if destroy is not None:
                        destroy()
        finally:
            with self._lock:
                self._stopping = False
            if provider is not None:
                threading.Thread(target=self._close, args=(provider,), name="vla-close", daemon=True).start()
        if was_running:
            log.info("vla stopped (%s)", self._topic)
        # Stopping publishing is not stopping the robot. The driver's watchdog
        # is what brings it to rest, which is the point of it being there.
        return {"state": "idle"}

    def _info(self, *, probe=False, refresh=False):
        with self._lock:
            now = time.monotonic()
            self._sync_expiry(self._wall_ms(), now)
            result = {
                "state": self._state(),
                "topic": self._topic,
                "format": self._format(),
                "provider": self._cfg.get("provider") or "mock",
                "providers_available": sorted(discover()),
                "providers_unavailable": dict(discover.errors),
                "task": self._task,
                "rate_hz": self._rate_hz,
                "ttl_ms": self._ttl_ms,
                "published": self._published,
                # What `resume` will do. `pause` and `interrupt` both leave the
                # card reporting `state: paused` — the only thing that tells
                # them apart afterwards is whether the plan survived, and
                # without this number nothing exposes that. A halted card
                # showing 0 here will re-infer; one showing 9 will replay.
                "chunk_pending": max(0, len(self._chunk) - self._chunk_index),
                "capabilities": dict(self._capabilities),
                "execution_mode": "sync_chunk" if self._sync is not None else "continuous",
                "sync_phase": self._sync.phase if self._sync is not None else None,
                "sync_lease_pending": self._sync is not None and self._sync.active is not None,
                "session_id": self._session_id,
                "generation": self._generation,
                "inference_in_flight": self._worker.busy or self._inflight_provider is not None,
                "infer_ewma_ms": None if self._infer_ewma_s is None else self._infer_ewma_s * 1000,
                "prefetches": self._prefetches,
                "cameras": (self._binding or {}).get("cameras", {}),
                "control_interface": dict(self._descriptor),
                "error": self._last_error,
                # Present only while something is being fetched, so a caller can
                # tell "still loading" from "loading, 40% of 906 MB in".
                **({"message": self._load_status} if self._load_status else {}),
            }
            if not probe or (self._running and self._capabilities):
                return result
            result["capabilities"] = {}  # A stopped provider's last capabilities are not live.
            key = None  # Local checkpoint metadata is read afresh; only cloud probes use the TTL.
            if result["provider"] == "vla_cloud" and self._cfg.get("endpoint"):
                key = tuple(self._cfg.get(name) for name in _PROBE_CONFIG_KEYS)
                cached = self._capability_probe_cache
                if not refresh and cached is not None and cached[0] == key and now < cached[1]:
                    result["capabilities"] = deepcopy(cached[2])
                    return result
            elif result["provider"] != "smolvla":
                return result
            cfg = dict(self._cfg)
            token = self._capability_probe_token = object()
            generation = self._generation

        try:
            if cfg["provider"] == "smolvla":
                from .providers.smolvla import SmolVLAProvider
                capabilities = SmolVLAProvider.probe_capabilities(cfg)
            else:
                capabilities = self._probe_cloud_capabilities(cfg)
        except Exception:  # No provider exception text, URL or credentials belong in the reply or log.
            capabilities = None

        with self._lock:
            if self._running and self._capabilities:
                return self._info()
            if token is not self._capability_probe_token or self._generation != generation:
                result = self._info()
                result["capabilities"] = {}
                result["probe_error"] = _PROBE_ERROR
            elif capabilities is None:
                self._capability_probe_cache = None
                result["probe_error"] = _PROBE_ERROR
            else:
                if key is not None:
                    self._capability_probe_cache = (key, time.monotonic() + _PROBE_TTL_S, capabilities)
                result["capabilities"] = deepcopy(capabilities)
            return result

    @staticmethod
    def _probe_cloud_capabilities(cfg):
        from .providers.vla_cloud import VLACloudProvider

        timeout_ms = float(cfg.get("timeout_ms", 500))
        if not math.isfinite(timeout_ms) or timeout_ms <= 0:
            raise ValueError("invalid probe timeout")
        provider = VLACloudProvider({}, {**cfg, "timeout_ms": min(timeout_ms, 1500)})
        try:
            return deepcopy(provider.capabilities())
        finally:
            provider.close()

    def _config(self, args: dict):
        with self._lock:
            # Core replays saved instance settings before execute, pause, resume and interrupt.
            if (self._running or self._starting) and any(
                    key in args and args[key] != self._cfg.get(key, default)
                    for key, default in (("execution_mode", "continuous"), ("sync_chunk", {}))):
                return self._error("stop VLA before changing the negotiated execution mode")
            if any(name in args and args[name] != self._cfg.get(name)
                   for name in ("provider", *_PROBE_CONFIG_KEYS)):
                self._capability_probe_cache = None
                self._capability_probe_token = None
            elif self._cfg.get("provider") == "smolvla" and {"model_name", "model_dir", "models"} & args.keys():
                self._capability_probe_token = None  # Discard any in-flight read of the previous checkpoint.
            for key, value in (args or {}).items():
                if key not in ("action", "instance_id"):
                    self._cfg[key] = value
            if "topic" in (args or {}):
                self._topic = args["topic"] or DEFAULT_TOPIC
            return {"state": "running" if self._running else "idle", "config": dict(self._cfg)}

    # ── publishing ───────────────────────────────────────────────────────────

    # ── 观测输入 ─────────────────────────────────────────────────────────────

    # DDS 发现要多久。一个刚建好的 node 对 ROS 图一无所知，而发现是异步的 ——
    # 同一个域里已经有几十个端点时，第一次查到齐通常在一秒上下。
    GRAPH_DISCOVERY_S = 5.0

    def _await_graph(self, node, topics):
        """等 ROS 图发现完这些话题，再回答它们是什么类型。

        **不等的话这张卡片能不能启动取决于 DDS 发现快不快。** 真机实测
        （G1，2026-09-21）：进程刚起来时第一次 start 报「/ubuntu/camera/rgb(无发布
        者)」而拒绝，隔几秒再 start 同一条参数就成功了 —— 话题一直在以 12 Hz 发，
        变的只是 node 有没有来得及发现它。

        拒绝本身是对的（连错了就该在启动时说），错的是把「还没发现」和「真的没有」
        当成同一件事。等待把前者排除掉，于是报出来的「无发布者」才真的是无发布者。
        """
        import time as _time

        wanted = set(topics)
        deadline = _time.monotonic() + self.GRAPH_DISCOVERY_S
        by_type: dict = {}
        while True:
            by_type = dict(node.get_topic_names_and_types())
            if wanted.issubset(by_type):
                return by_type
            if _time.monotonic() >= deadline:
                return by_type
            _time.sleep(0.1)

    def _bind_inputs(self, node, topics, capabilities, input_bindings=None, *, token=None):
        """A wire determines its topic; its declaration or operator map determines the feature."""
        # ROS 的 import 留到真要建订阅时 —— 角色判断只看类型名的字符串，而
        # "什么都没连所以拒绝"这条路不该需要一个 ROS 环境才能走到。
        by_type = self._await_graph(node, topics)
        bound, unknown = {"images": {}, "state": None}, []
        wires = {}
        if input_bindings is not None:
            if not isinstance(input_bindings, list) or any(not isinstance(w, dict)
                    or not isinstance(w.get('topic'), str) for w in input_bindings):
                return None, 'invalid input_bindings'
            wires = {w['topic']: w for w in input_bindings}
            if len(wires) != len(input_bindings) or set(wires) != set(topics):
                return None, 'input_bindings must match actual canvas input topics exactly'
        image_wires = []
        for topic in topics:
            types = by_type.get(topic) or []
            wire = wires.get(topic)
            if any(name.endswith(('CompressedImage', 'Image')) for name in types):
                if wire is not None and (wire.get('format') not in ('image/jpeg', 'image/png', 'image/depth-zlib') or
                                         not any(t.endswith('/CompressedImage') for t in types)):
                    return None, f'{topic}: expected a compressed image from the declared port'
                image_wires.append(wire if wire is not None else {'topic': topic, 'format': 'image/jpeg'})
            elif any(name.endswith('String') for name in types):
                if wire is not None and wire.get('format') != 'state/joint':
                    return None, f'{topic}: expected a declared state/joint port'
                if bound['state'] is not None:
                    return None, 'multiple state inputs are ambiguous'
                bound['state'] = topic
            else:
                if wire is not None:
                    return None, f'{topic}: required bound input is missing or has an unknown DDS type'
                unknown.append(f"{topic}({'/'.join(types) or '无发布者'})")
        expected_keys = capabilities.get('camera_keys')
        try:
            cameras = resolve_cameras(image_wires, self._cfg.get('camera_map'), legacy_single=True,
                                      expected_keys=expected_keys)
        except ValueError as error:
            return None, str(error)
        if cameras:
            bound['cameras'] = cameras
            bound['named_cameras'] = any(v['id_source'] != 'legacy_single' for v in cameras.values())
        bound['images'] = {key: view['topic'] for key, view in cameras.items()}
        if any(view['format'] == 'image/png' for view in cameras.values()):
            try:
                import PIL.Image  # noqa: F401 — PNG conversion needs Pillow before the first inference.
            except (ImportError, OSError):
                return None, 'image/png requires Pillow (PIL.Image); install Pillow or use image/jpeg'
        depth_format = 'image/depth-zlib'
        formats = capabilities.get('camera_formats')
        if (any(view['format'] == depth_format for view in cameras.values()) or
                isinstance(formats, dict) and depth_format in formats.values()):
            if self._cfg.get('provider') != 'vla_cloud':
                return None, 'image/depth-zlib requires vla_cloud'
            # Compare the encodings sent to /infer, where PNG is still converted to JPEG.
            wire_formats = {key: depth_format if view['format'] == depth_format else 'image/jpeg'
                            for key, view in cameras.items()}
            if formats != wire_formats:
                return None, 'image/depth-zlib requires matching endpoint camera_formats by cam_key'
            # Size belongs to the connected depth port, not the model's RGB resize setting.
            bound['depth_bytes'] = {}
            for key, view in cameras.items():
                if view['format'] != depth_format:
                    continue
                info = wires[view['topic']].get('camera_info', {})
                width, height = info.get('width'), info.get('height')
                if width is None and height is None:
                    continue  # Legacy depth publisher without geometry.
                if (type(width) is not int or type(height) is not int or width <= 0 or height <= 0
                        or width * height * 2 >= sys.maxsize):  # zlib takes expected bytes + 1
                    return None, f'{key}: invalid depth camera_info width/height'
                bound['depth_bytes'][key] = width * height * 2  # uint16 millimetres

        if self._cfg.get('execution_mode') == 'sync_chunk' and len(cameras) > 1 and expected_keys is None:
            return None, 'sync_chunk with multiple cameras requires explicit model camera_keys'
        if bound.get('named_cameras') and expected_keys is not None and (
                not isinstance(expected_keys, list) or not all(isinstance(k, str) for k in expected_keys)
                or len(expected_keys) != len(cameras) or set(expected_keys) != set(cameras)):
            return None, f'camera keys differ: model requires {expected_keys}, canvas supplies {sorted(cameras)}'

        needs_state = bool(capabilities.get("needs_state"))
        n_cameras = int(capabilities.get("n_cameras") or 0)
        missing = []
        if n_cameras and n_cameras != len(cameras):
            missing.append(f"相机 {len(bound['images'])}/{n_cameras} 路")
        if needs_state and not bound["state"]:
            missing.append("本体状态")
        # 增量模型（末端 delta）要机器人报出自己当前的末端位姿。它和本体状态走
        # **同一路话题**，所以这里检查的是同一个绑定 —— 载荷里有没有 `eef` 字段
        # 要等第一帧到了才知道，那是 `observation()` 的事。
        if capabilities.get("needs_eef_state") and not bound["state"]:
            missing.append("末端位姿（模型输出的是末端增量，需要基准位姿）")
        if missing:
            return None, ("模型需要的观测没有连上：" + "、".join(missing)
                          + "。请在画布上把相机卡片、以及驱动命令卡片的状态输出"
                            "连到本卡片的输入端口。"
                          + (f"（无法识别的输入：{'、'.join(unknown)}）" if unknown else ""))

        # 每种消息类型只在真的要订它时才 import：开环的 provider（mock）不连
        # 任何东西也能跑，不该因为进程里没有 sensor_msgs 就起不来。
        qos = _sensor_qos()
        if bound["images"]:
            from sensor_msgs.msg import CompressedImage, Image

            for name, topic in bound["images"].items():
                types = by_type.get(topic) or []
                message_type = CompressedImage if any(
                    n.endswith("CompressedImage") for n in types) else Image
                node.create_subscription(
                    message_type, topic,
                    lambda message, key=name: self._current_wire(token, self._on_image, key, message), qos)
        if bound["state"]:
            from std_msgs.msg import String

            node.create_subscription(
                String, bound["state"], lambda msg: self._current_wire(token, self._on_state, msg), qos)
        return bound, ""

    def _current_wire(self, token, fn, *args):
        with self._lock:
            if token is self._wire_token and (token is None or self._running):
                return fn(*args)

    def _bind_feedback(self, node, inputs, options, token):
        from std_msgs.msg import String

        topics = {"state": options["ready_topic"], "terminal": options["receipt_topic"]}
        if set(topics.values()) & {*inputs, self._topic}:
            raise ValueError("sync feedback topics must be distinct from observations and commands")
        graph = self._await_graph(node, topics.values())
        for kind, topic in topics.items():
            if set(graph.get(topic) or []) != {"std_msgs/msg/String"}:
                raise ValueError(f"sync feedback {topic} is not a ROS String topic")
            qos = _receipt_qos(node, topic) if kind == "terminal" else _sensor_qos()
            node.create_subscription(
                String, topic, lambda msg, k=kind: self._current_wire(token, self._on_feedback, msg, k), qos)

    def _on_feedback(self, message, kind):
        try:
            return self.ingest_feedback(json.loads(message.data), kind)
        except (ValueError, TypeError, AttributeError, RecursionError):
            return False

    def ingest_feedback(self, payload, expected_kind=None):
        """Inject the same checked downstream payload as a ready/receipt subscriber."""
        with self._lock:
            if not self._running or self._sync is None:
                return False
            mono = time.monotonic()
            accepted = self._sync.feedback(payload, self._wall_ms(), mono, expected_kind=expected_kind)
            if self._sync.blocked:
                self._clear_chunk()
                self._job = None
                fallback = "sync_chunk stopped: downstream abort or unconfirmed lease"
                if accepted and payload.get("kind") == "terminal" and payload.get("status") == "aborted":
                    reason = payload.get("reason")
                    if isinstance(reason, str):
                        reason = " ".join("".join(" " if c.isspace() else c for c in reason
                                                  if c.isspace() or not category(c).startswith("C")).split())[:160].rstrip()
                    self._last_error = (
                        f"sync_chunk stopped: downstream aborted ({reason})" if isinstance(reason, str) and reason
                        else fallback)
                elif self._sync.active is not None or not self._last_error:
                    self._last_error = fallback
            return accepted

    def _on_image(self, name, message):
        data = bytes(getattr(message, "data", b"") or b"")
        stamp = getattr(getattr(message, 'header', None), 'stamp', None)
        sec, nano = getattr(stamp, "sec", None), getattr(stamp, "nanosec", None)
        ns = sec * 10**9 + nano if type(sec) is int and sec >= 0 and type(nano) is int and 0 <= nano < 10**9 else 0
        return self._store_image(name, data, ns if ns > 0 else None, time.monotonic())

    def ingest_image(self, name, data, *, stamp_ms, received_mono, stamp_ns=None):
        """Test/shadow ingress; never rewrites a supplied source timestamp."""
        if type(stamp_ms) is not int or stamp_ms <= 0:
            return False
        ns = stamp_ms * 10**6 if stamp_ns is None else stamp_ns
        if type(ns) is not int or ns // 10**6 != stamp_ms:
            return False
        with self._lock:
            return self._store_image(name, data, ns, received_mono)

    def _store_image(self, name, data, ns, mono):
        now = self._wall_ms()
        if (not isinstance(name, str) or not name or not isinstance(data, (bytes, bytearray)) or not data or
                not self._finite(mono) or not 0 <= mono <= time.monotonic()):
            return False
        required = (self._binding or {}).get("images", {})
        if required and name not in required:
            return False
        if self._sync is not None and (ns is None or not 0 < ns // 10**6 <= now):
            return False
        with self._obs_lock:
            previous = self._image_ns.get(name)
            if (ns is not None and previous is not None and
                    (ns < previous or (self._sync is not None and ns == previous)) or
                    mono < self._image_mono.get(name, 0)):
                return False
            self._images[name] = bytes(data)
            self._image_ns[name] = ns
            self._image_ms[name] = ns // 10**6 if ns is not None else now
            self._image_mono[name] = mono
        return True

    def _on_state(self, message):
        try:
            payload = json.loads(message.data)
        except (ValueError, TypeError, AttributeError, RecursionError):
            return False
        return self.ingest_state_payload(payload)

    def ingest_state_payload(self, payload):
        if not isinstance(payload, dict):
            return False
        values = payload.get("values")
        eef = payload.get("eef")
        ms = payload.get("stamp_ms")
        ns = payload.get("stamp_ns", ms * 10**6 if type(ms) is int else None)
        ns = ns if type(ns) is int and ns > 0 else None
        with self._lock, self._obs_lock:
            if not isinstance(values, list) or not values or not all(self._finite(v) for v in values):
                return False
            if self._sync is not None:
                names = self._descriptor["joint_names"]
                labels = [payload[k] for k in ("names", "joint_names") if k in payload]
                if (not labels or any(n != names for n in labels) or len(values) != len(names) or
                        ns is None or not 0 < ns // 10**6 <= self._wall_ms() or
                        ("stamp_ms" in payload and (type(ms) is not int or ms != ns // 10**6))):
                    return False
            if self._state_ns is not None and ns is not None and (
                    ns < self._state_ns or (self._sync is not None and ns == self._state_ns)):
                return False
            self._proprio = list(values)
            self._eef = list(eef) if isinstance(eef, list) and all(self._finite(v) for v in eef) else None
            self._state_ns = ns
            self._state_ms = ns // 10**6 if ns is not None else self._wall_ms()
            self._state_mono = time.monotonic()
        return True

    # 订阅建上了却一直收不到，要多久才算"不对劲"。给到几秒是因为相机启动、DDS
    # 发现、模型加载都会让头几拍空手 —— 那是正常的，不该在启动瞬间就报错。
    STARVED_AFTER_S = 3.0

    def _report_starvation(self, capabilities: dict):
        """观测一直不来，就把它写进 `error`，而不是静默地不发。

        这是 QoS 那个 bug 教出来的一条：`_bind_inputs` 只能核对"话题连上了没"，
        核对不了"消息收到了没"。订阅建立成功而一条消息都不来，在 DDS 里是常态
        （QoS 不兼容、发布者其实没在发、域不同），而卡片此前对这三种情况的表现
        完全一样 —— `state: running`、`error: ""`、`published: 0`。

        不改成拒绝启动：启动那一刻本来就还没有消息，拒了会把所有正常启动也拒掉。
        能做的是**在持续缺失的时候说出缺的是什么**。
        """
        import time as _time

        now = _time.monotonic()
        if not self._starved_since:
            self._starved_since = now
            return
        if now - self._starved_since < self.STARVED_AFTER_S:
            return

        with self._obs_lock:
            required = (self._binding or {}).get('images', {})
            have_images = len(self._images.keys() & required.keys()) if required else len(self._images)
            have_state = self._proprio is not None
            have_eef = self._eef is not None
        want_images = int(capabilities.get("n_cameras") or 0)
        missing = []
        if want_images > have_images:
            missing.append(f"图像 {have_images}/{want_images} 路")
        if capabilities.get("needs_state") and not have_state:
            missing.append("本体状态")
        if capabilities.get("needs_eef_state") and not have_eef:
            missing.append("末端位姿")
        if not missing:
            return
        text = (f"订阅建立了但 {now - self._starved_since:.0f} 秒没收到："
                f"{'、'.join(missing)}。话题名对得上而消息不来，最常见的是 QoS 不"
                "兼容（发布者 BEST_EFFORT、订阅者 RELIABLE，DDS 直接不匹配，"
                "只在 ROS 日志里留一行 warning），其次是发布者其实没在发")
        with self._lock:
            if self._last_error != text:
                log.warning("vla %s", text)
            self._last_error = text

    def observation(self):
        """当前观测，或 None —— provider 要而没有的东西缺一样就返回 None。

        `t_capture_ms` 取各路里最旧的时间戳，检查整帧是否仍然有效。
        """
        with self._obs_lock:
            images = dict(self._images)
            required = (self._binding or {}).get('images', {})
            if required and set(images) != set(required):
                return None
            # First frame may come from B; inference order is the frozen feature order.
            if required:
                images = {key: images[key] for key in required}
            refs = ({'images': {key: self._image_ns[key] for key in images}, 'state': self._state_ns}
                    if (images or self._sync is not None) and self._state_ns and
                    all(self._image_ns.get(key) for key in images) else None)
            image_ms = dict(self._image_ms)
            state = list(self._proprio) if self._proprio is not None else None
            eef_state = list(self._eef) if self._eef is not None else None
            state_ms = self._state_ms
            received = {"images": {key: self._image_mono.get(key) for key in images}, "state": self._state_mono}

        capabilities = self._capabilities or {}
        if int(capabilities.get("n_cameras") or 0) > len(images):
            return None
        if capabilities.get("needs_state") and state is None:
            return None
        # 和 `needs_state` 同样的处理：模型要而观测里没有，就不发这一拍。凑一个
        # 单位位姿上去，手臂会飞到原点附近一个看起来挺合理的地方，而上游每一道
        # 检查都满意。
        if capabilities.get("needs_eef_state") and eef_state is None:
            return None

        stamps = [ms for ms in image_ms.values() if ms]
        if state_ms:
            stamps.append(state_ms)
        return Observation(images=images, state=state, eef_state=eef_state,
                           prompt=self._task,
                           t_capture_ms=min(stamps) if stamps else 0, obs_stamps_ns=refs,
                           depth_bytes=(self._binding or {}).get('depth_bytes'),
                           named_cameras=(self._binding or {}).get('named_cameras', False), received_mono=received)

    def _close_node(self):
        """拆掉 ROS 节点。start 半途失败时必须走这一步 —— 留下一个已注册到
        executor 的节点，下一次 start 会撞上同名节点而失败，而症状（"节点名已
        存在"）和真正的原因（上一次启动没清干净）看不出关系。"""
        with self._lock:
            node, self._node = self._node, None
            self._publisher = self._timer = None
        if node is None:
            return
        try:
            if self._executor is not None:
                self._executor.remove_node(node)
            node.destroy_node()
        except Exception:      # noqa: BLE001
            pass

    def _open_publisher(self, mode: str):
        from rclpy.node import Node
        from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
        from std_msgs.msg import String

        qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            # One deep: a queued command is a stale command, and the receiver
            # would drop it on ttl anyway.
            depth=1,
            durability=DurabilityPolicy.VOLATILE,
        )
        node = Node("actucore_vla")
        token = self._wire_token
        try:
            publisher = node.create_publisher(String, self._topic, qos)
            timer = node.create_timer(1.0 / self._rate_hz, lambda: self._current_wire(token, self._tick))
        except Exception:
            node.destroy_node()
            raise
        # **不在这里 add_node。** 订阅要在 `_bind_inputs` 里建，而在一个已经交给
        # executor 的 node 上新建 subscription，回调可能永久不触发 —— 这个仓库已经
        # 记录过一次（perception 的 stop/start 循环），而表现是最难查的那种：ROS 图
        # 里订阅在、QoS 匹配、executor 在转、timer 回调照常跑，只有 subscription 的
        # 回调一次都不来。真机实测 2026-09-21 的 G1 上就是这样。
        #
        # 所以顺序是：建 node → 建完所有实体 → 再 `_attach_node()` 交给 executor。
        with self._lock:
            self._node, self._publisher, self._timer = node, publisher, timer

    def _attach_node(self):
        """实体都建完了，才把 node 交给 executor。见 `_open_publisher` 的注释。"""
        node = self._node
        if node is not None and self._executor is not None:
            self._executor.add_node(node)

    def _tick(self):
        # The send and every generation change share this lock. A callback that
        # acquired it before a stop can send; none can send the old result after
        # the stop takes effect. No provider code is run by the timer.
        with self._lock:
            try:
                self._advance(self._wall_ms(), time.monotonic())
            except Exception as error:  # noqa: BLE001
                self._last_error = f"{type(error).__name__}: {error}"
                self._invalidate(drop_chunk=True)

    @staticmethod
    def _wall_ms():
        return int(time.time() * 1000)

    @staticmethod
    def _finite(value):
        try:
            return type(value) in (int, float) and math.isfinite(value)
        except OverflowError:
            return False

    @classmethod
    def _actions(cls, result, width, horizon=None, min_steps=1):
        if not isinstance(result, (list, tuple)) or not result:
            raise RuntimeError("provider returned an empty or malformed chunk")
        if len(result) < min_steps or (type(horizon) is int and len(result) > horizon):
            raise ValueError("action chunk length disagrees with negotiated steps")
        if not width and isinstance(result[0], (list, tuple)):
            width = len(result[0])
        if not width or any(not isinstance(row, (list, tuple)) or len(row) != width or
                            any(not cls._finite(v) for v in row) for row in result):
            raise ValueError("action chunk has a wrong width or non-finite/non-numeric value")
        return [list(row) for row in result]  # validate the entire reply, even an unplayed tail

    def _obs_budget(self):
        if self._sync is not None:
            return self._sync.options["max_infer_wait_ms"]
        declared = (self._descriptor.get("rate") or {}).get("max_obs_age_ms")
        return declared if self._finite(declared) and declared > 0 else None

    def _fresh_stamp(self, stamp, wall):
        budget = self._obs_budget()
        return 0 < stamp <= wall and (budget is None or wall - stamp <= budget)

    def _admit_observation(self, obs, wall, mono):
        stamp = obs.t_capture_ms or wall  # only legacy continuous/open-loop permits a local stamp
        if not self._fresh_stamp(stamp, wall):
            return None
        budget = self._obs_budget()
        if budget is None:
            return stamp, math.inf
        received = obs.received_mono or {}
        receipts = [v for v in (*received.get("images", {}).values(), received.get("state")) if v is not None]
        expiry = min(mono + (budget - (wall - stamp)) / 1000,
                     (min(receipts) + budget / 1000) if receipts else math.inf)
        return (stamp, expiry) if mono < expiry else None

    def _submit(self, obs, wall, mono) -> bool:
        provider = self._provider
        if provider is None or self._inflight_provider is not None or self._worker.busy:
            return False
        timing = self._admit_observation(obs, wall, mono) if obs is not None else (None, math.inf)
        if timing is None:
            return False
        stamp, obs_expiry = timing
        expiry = min(obs_expiry, mono + self._request_timeout_ms / 1000)
        token = object()
        self._job = (token, obs, stamp, expiry, obs_expiry, mono)
        self._inflight_provider = provider
        width = self._descriptor.get("dof") or self._capabilities.get("action_dim")
        horizon = self._capabilities.get("chunk_size")
        steps = self._sync.options["exec_steps"] if self._sync else 1
        rtc = self._sync is None and obs is not None and self._capabilities.get("supports_rtc") is True
        if rtc:
            previous, start = self._chunk, self._chunk_index
            remaining = len(previous) - start
            delay = round((self._infer_ewma_s or 0) * self._rate_hz)
            delay = max(0, min(horizon - 2, delay, remaining - 1)) if type(horizon) is int else 0

        def work():
            try:
                healthy = bool(provider.health())
                hints = {}
                if healthy and rtc:
                    # Inspect in the worker; never retry a provider that raised TypeError inside infer.
                    try:
                        params = inspect.signature(provider.infer).parameters
                    except (TypeError, ValueError):
                        params = {}
                    accepts_kwargs = any(p.kind == p.VAR_KEYWORD for p in params.values())
                    if accepts_kwargs or "inference_delay" in params:
                        hints["inference_delay"] = delay
                    if remaining > 0 and (accepts_kwargs or "prev_chunk" in params):
                        hints["prev_chunk"] = [step[:] for step in previous[start:]]
                with self._lock:
                    still_wanted = (self._job is not None and self._job[0] is token and
                                    (self._sync is None or obs is None or
                                     self._sync.can_infer(obs, self._wall_ms(), time.monotonic())))
                if not still_wanted or not healthy or obs is None or time.monotonic() >= expiry:
                    return healthy, None
                actions = self._actions(provider.infer(deepcopy(obs), **hints), width, horizon, steps)
                return healthy, actions
            finally:
                self._release_provider(provider)

        if not self._worker.submit(token, work):
            self._job = self._inflight_provider = None
            self._last_error = "could not start the single inference worker"
            return False
        return True

    def _release_provider(self, provider):
        with self._lock:
            self._inflight_provider = None
            retired = self._provider is not provider
        if retired:
            self._close(provider)

    def _collect(self, wall, mono):
        result = self._worker.poll()
        job = self._job
        if job is None:
            return
        token, obs, stamp, expires, obs_expiry, submit_mono = job
        if mono >= expires or (stamp is not None and not self._fresh_stamp(stamp, wall)):
            self._job = None  # timeout invalidates the result, not the occupied thread
            self._last_error = "inference exceeded its observation/time budget"
            return
        if result is None or result[0] is not token:
            return
        self._job = None
        _, answer, error = result
        if error is not None:
            self._last_error = f"{type(error).__name__}: {error}"
            return
        self._provider_ready, actions = answer
        if not actions:
            return
        gate = self._sync
        if gate is not None:
            actions = actions[:gate.options["exec_steps"]]
        else:
            latency = max(0.0, mono - submit_mono)
            previous = self._infer_ewma_s
            self._infer_ewma_s = latency if previous is None else .7 * previous + .3 * latency
            if (self._chunk_index < len(self._chunk) and mono < self._chunk_expiry
                    and self._fresh_stamp(self._chunk_obs_ms, wall)):
                # Only align across a live overlap, never on first playback or after a gap.
                skip = min(round(latency * self._rate_hz), max(0, len(actions) - 3))
                actions = actions[skip:]
                n = min(4, len(self._chunk) - self._chunk_index, len(actions))
                # Each pose is xyz + quaternion. Keep the new quaternion at unit length.
                quaternions = set()
                width = len(actions[0])
                for group in self._descriptor.get("groups") or [self._descriptor]:
                    mode = str(group.get("mode") or "").strip() or self._descriptor.get("mode")
                    if mode == "eef_pose":
                        offset = int(group.get("offset", 0))
                        end = min(width, offset + int(group.get("count", width)))
                        for start in range(max(0, offset), end - 6, 7):
                            quaternions.update(range(start + 3, start + 7))
                for k in range(n):
                    w = .5 * (1 - math.cos(math.pi * (k + 1) / (n + 1)))
                    old = self._chunk[self._chunk_index + k]
                    for i, value in enumerate(actions[k]):
                        if i not in quaternions:
                            actions[k][i] = (1 - w) * old[i] + w * value
        self._set_chunk(actions, obs, stamp, obs_expiry)
        self._last_error = ""

    def _set_chunk(self, actions, obs, stamp, expiry):
        self._chunk, self._chunk_index = actions, 0
        self._chunk_observation, self._chunk_expiry = obs, expiry
        self._chunk_obs_ms = stamp

    def _advance(self, wall, mono):
        self._collect(wall, mono)
        self._sync_expiry(wall, mono)
        if self._publisher is None or not self._running:
            return
        if self._paused:
            if not self._provider_ready:
                self._submit(None, wall, mono)
            return
        if not self._task.strip():
            return
        gate = self._sync
        if gate is not None and gate.active is not None and not gate.can_step(wall, mono):
            self._clear_chunk()
            if gate.blocked:
                self._last_error = "sync_chunk stopped: aborted, expired or missing terminal receipt"
            return
        if self._chunk_index >= len(self._chunk):
            obs = self.observation()
            if obs is None:
                self._report_starvation(self._capabilities)
            else:
                self._starved_since = 0.0
            if gate is not None and not gate.can_infer(obs, wall, mono):
                obs = None
            if obs is not None or not self._provider_ready:
                self._submit(obs, wall, mono)
            return

        if wall < self._last_stamp_ms:
            self._last_error = "wall clock regressed; no command was sent"
            self._invalidate(drop_chunk=True)
            return
        if (gate is None or gate.active is None) and (mono >= self._chunk_expiry or
                not self._fresh_stamp(self._chunk_obs_ms, wall)):
            self._last_error = "observation expired before command dispatch"
            self._clear_chunk()
            return
        if (gate is None and self._chunk_index > 0 and self._chunk_observation is not None
                and self._job is None and not self._worker.busy and self._inflight_provider is None):
            size = len(self._chunk)  # Already sent one step and still playing: size >= 2.
            if self._infer_ewma_s is None:
                lead = max(1, size // 2)
            else:
                latency = math.ceil(self._infer_ewma_s * self._rate_hz)
                if size >= 12 and self._capabilities.get("supports_rtc") is True:
                    lead = max(size // 2, min(size - 1, latency + 4))
                else:
                    lead = max(3, min(size - 1, latency + 2))
            if size - self._chunk_index <= lead:
                obs = self.observation()
                # Don't replace a playing plan from the same sensor sample. Open-loop has no stamp.
                if (obs is not None and (not obs.t_capture_ms or obs.t_capture_ms > self._chunk_obs_ms)
                        and self._submit(obs, wall, mono)):
                    self._prefetches += 1
        if gate is not None and gate.active is None:
            self._chunk_id += 1
            # State ingestion and this tick both hold _lock.
            measured = self._proprio, self._state_ms, self._state_mono
            if not gate.begin(self._session_id, self._generation, self._chunk_id, self._chunk_observation,
                              wall, mono, len(self._chunk), measured=measured):
                self._last_error = "sync_chunk first step refused: state/joint, ready, authority or drift"
                self._clear_chunk()
                return
        from std_msgs.msg import String
        index = self._chunk_index
        message = self._command(wall, sync=gate.fields() if gate is not None else None)
        payload = String()
        payload.data = json.dumps(message, ensure_ascii=False, allow_nan=False)
        if gate is not None:
            # Once publish is attempted the step may reach DDS, even if publish raises.
            gate.sent(index, wall, mono)
        self._last_stamp_ms = wall
        self._publisher.publish(payload)
        self._published += 1

    def _sync_expiry(self, wall, mono):
        gate = self._sync
        if gate is not None and gate.expire(wall, mono):
            self._clear_chunk()
            self._job = None
            self._last_error = "sync_chunk stopped: expired or missing terminal receipt"

    def next_command(self) -> dict:
        """Synchronous continuous wire fixture; never used with a publisher or a sync lease."""
        with self._lock:
            if self._publisher is not None or self._sync is not None or self._paused:
                raise RuntimeError("next_command is only for offline continuous fixtures")
            if self._chunk_index < len(self._chunk):
                return self._command(self._wall_ms())
            if self._inflight_provider is not None or self._worker.busy:
                raise RuntimeError("inference already in flight")
            obs = self.observation()
            if obs is None and (self._binding or {}).get("images"):
                raise RuntimeError("required camera frame(s) missing")
            stamp = (obs.t_capture_ms if obs else 0) or self._wall_ms()
            provider = self._inflight_provider = self._provider
            generation = self._generation
            width = self._descriptor.get("dof")
        try:
            actions = self._actions(provider.infer(obs), width)
        finally:
            self._release_provider(provider)
        with self._lock:
            if generation != self._generation or self._publisher is not None:
                raise RuntimeError("offline generation changed during inference")
            self._set_chunk(actions, obs, stamp, math.inf)
            return self._command(self._wall_ms())

    def _command(self, wall, *, sync=None):
        values = self._chunk[self._chunk_index]
        index, size = self._chunk_index, len(self._chunk)
        self._chunk_index += 1
        self._seq += 1
        return build_message(
            seq=self._seq,
            values=values,
            mode=self._descriptor.get("mode", "joint_position"),
            dof=int(self._descriptor.get("dof") or len(values)),
            source=self.SOURCE,
            stamp_ms=wall,
            obs_stamp_ms=self._chunk_obs_ms,
            ttl_ms=self._ttl_ms,
            priority=int(self._cfg.get("priority", 50)),
            chunk_index=index,
            chunk_size=size,
            sync_chunk=sync,
        )

    # ── helpers ──────────────────────────────────────────────────────────────

    def _state(self) -> str:
        """idle | loading | paused | running.

        `loading` is a real state, not a nicety: a local provider reads its
        checkpoint's config in milliseconds and its weights in seconds, and
        agent-core has a watcher for exactly this (`api/config.py`
        `_settle_loading_item`). Skipping it would report ready while the card
        still cannot produce a command.
        """
        if self._starting and not self._running and self._wire_token is not None:
            # Downloading or constructing. agent-core's `_settle_loading_item`
            # watcher polls info() until this settles, which is exactly the
            # behaviour a multi-gigabyte fetch wants.
            return "loading"
        if not self._running:
            return "idle"
        if not self._provider_ready:
            return "loading"
        # Its own state rather than "running": an operator reading running
        # beside a motionless arm goes looking for a fault that is not there.
        # `loading` still wins — a paused card whose weights are not in yet is
        # not ready either, and saying "paused" would claim it is.
        if self._paused:
            return "paused"
        return "running"

    def _format(self) -> str:
        """输出口的格式串。协商之后由 descriptor 决定，之前由配置决定。

        两段式和 `_resources()` 同一条理由：画布连线在 start 之前，而 descriptor
        要 start 之后才有。默认 `joint_position` 是今天所有卡片的行为，所以这个
        字段不填的机器人一切照旧。
        """
        mode = self._descriptor.get("mode") or self._out_mode
        return FORMATS.get(mode, "control/joint")

    def _resources(self) -> list:
        """Physical channels this card occupies, for the ACP barrier.

        Taken from the negotiated descriptor's `groups` once there is one: only
        the downstream driver knows what it actually owns. Tianyi's action space
        is four channels (both arms, both hands); a card that kept claiming a
        single configured `arm` would let something else drive the hands while a
        policy was moving them.

        Before `start` there is no descriptor — the tool list is fetched long
        before anything is wired — so the configured value stands in. agent-core
        re-reads the schema on heartbeat (`api/mcp_manage.py` extracts
        `x-resource` there as well as at registration), so the negotiated set
        replaces it shortly after the card starts.

        `negotiate.check` refuses a descriptor whose `groups` are not objects, so
        in normal operation every entry here is a dict. The isinstance guard is
        for the one path that bypasses negotiation: this runs on *every* schema
        fetch, including fetches that happen after a descriptor was stored by
        some future caller that did not go through `_start`. Raising here does
        not fail this card — it fails `tools/list` for the whole bundle, leaving
        agent-core with no schema for anything and a canvas of cards with no
        ports. A resource that cannot be read is worth skipping; it is not worth
        that.
        """
        groups = self._descriptor.get("groups") or []
        negotiated = []
        for group in groups:
            if not isinstance(group, dict):
                continue
            resource = group.get("resource")
            if resource and resource not in negotiated:
                negotiated.append(resource)
        if negotiated:
            return negotiated

        configured = self._cfg.get("resource") or "arm"
        return configured if isinstance(configured, list) else [configured]

    def _error(self, message: str) -> dict:
        with self._lock:
            self._last_error = message
        log.warning("vla: %s", message)
        return {"state": "error", "message": message}

    @staticmethod
    def _close(provider):
        if provider is None:
            return
        try:
            provider.close()
        except Exception as error:      # noqa: BLE001
            log.warning("vla provider close failed: %s", error)
