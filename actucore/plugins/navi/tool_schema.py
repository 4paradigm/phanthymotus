"""Tool & config schema declaration for the `navi` ActuCore plugin."""

from __future__ import annotations

from . import policy as policy_mod


def build_navi_tools(
    *,
    cfg: dict,
    topic: str,
    view_topic: str,
    head_topic: str,
    topic_format: str,
    head_topic_format: str,
    tuning_fields: tuple[str, ...],
    acp_timeout_s: float,
) -> list:
    tuning_properties = {
        "stop_distance_m": {
            "type": "number",
            "minimum": 0,
            "title": "目标停止距离 stop_distance_m（m）",
            "description": (
                "期望停在目标前的距离，按相机到目标"
                "计算；到达距离阈值为此值加停止容差"
            ),
        },
    }
    stop_tolerance_spec = {
        "type": "number",
        "minimum": 0,
        "default": policy_mod.Config.__dataclass_fields__["stop_tolerance_m"].default,
        "title": "本次停止距离容差 stop_tolerance_m（m）",
        "description": (
            "仅覆盖本次 navigate_to；不写入卡片配置。"
            "未填时每次恢复 0.05m，用于容纳相机测距误差。"
            "距离不大于停止距离加该容差时满足距离条件，"
            "仍需有效观测及原有对正条件。"
        ),
    }
    for key, spec in tuning_properties.items():
        spec["default"] = cfg.get(
            key, policy_mod.Config.__dataclass_fields__[key].default
        )
    return [{
        "name": "navi",
        "type": "processor",
        "multiInstance": False,
        "description": (
            "导航：可以按已保存的地图标记前往地点，也可以朝视觉目标走过去。目标不在视野里时会**自行"
            "原地转身搜索**，所以不需要先手动转动机器人。"
            "路上按深度减速避障，到设定距离停下。"
            "底盘速度范围、横移能力、搜索转速和转向响应均从"
            "下游 Driver 描述符读取；未声明响应时使用通用默认"
            "转向P。info 可查看最终采用的限制和增益。"
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": [
                        "start", "stop", "list_visible_objects",
                        "navigate_to", "navigate_to_place", "rotate_to", "stop_navigation",
                        "pause", "resume", "info", "config",
                    ],
                },
                "tag_name": {"type": "string", "description": "所选地图中的地点标记全名"},
                "target": {
                    "type": "string",
                    "description": (
                        "目标物体名称。用 list_visible_objects "
                        "返回的 key（如 chair#azure）最准；"
                        "也接受纯名字，但同名多个时挑哪一个不保证"
                    ),
                },
                "continuous": {
                    "type": "boolean",
                    "default": True,
                    "description": (
                        "rotate_to 模式：true 持续跟随目标旋转直到 "
                        "stop_navigation；false 对准一次即完成回调"
                    ),
                },
                "search": {
                    "type": "boolean",
                    "description": (
                        "rotate_to 丢失目标时是否原地旋转搜索。"
                        "接 head_servo 时自动左右往复扫视"
                    ),
                },
                "actuator": {
                    "type": "string",
                    "enum": ["auto", "head", "base"],
                    "default": "auto",
                    "description": (
                        "rotate_to 执行器选择（同时接 loco_servo 与 head_servo 时生效）："
                        "auto=底盘水平对准+头部上下俯仰；"
                        "head=仅转头跟随（底盘静止）；"
                        "base=仅转底盘（头部回正）。"
                    ),
                },
                **{key: dict(spec) for key, spec in tuning_properties.items()},
                "stop_tolerance_m": dict(stop_tolerance_spec),
                # Handed over by agent-core from the card wired downstream.
                # Not operator-editable: it is a reading of another card,
                # and a hand-typed copy is a copy that goes stale.
                "control_interface": {"type": "object"},
                "control_interfaces": {"type": "object"},
                "scan_info": {"type": "object"},
            },
            "required": ["action"],
            "x-action-params": {
                "list_visible_objects": {
                    "params": [],
                    "description": (
                        "列出**当前视野里**稳定看到的物体（最近若干帧"
                        "的交集，单帧检测会闪）。"
                        "用在**需要甄别或让人挑选**的时候：眼前有好几"
                        "个同类、要报给用户看、或者指令本身含糊（「过去"
                        "那边」）。目的明确的寻找和跟随不用先调它，"
                        "直接 navigate_to 即可。"
                        "另外它只看得到眼前 —— 返回为空**不代表目标不"
                        "存在**，navigate_to 会自己转身去找，别拿它当"
                        "存在性检查。"
                    ),
                },
                "navigate_to": {
                    "params": ["target", "stop_distance_m", "stop_tolerance_m"],
                    "description": (
                        "朝目标走过去。**目标不必现在就看得见** —— 看不见时会"
                        "自行原地转身搜索，转满一圈仍未找到才算失败，所以不要"
                        "为了让它「先看见」而自己去发转向指令。已在导航时再调"
                        "即为换目标（旧目标立即作废）。异步：立即返回 "
                        "action_id，到达或失败时回调通知，失败的回调里带着原因"
                        "（没找到 / 被挡住 / 长时间没有进展）。"
                        "**如果失败原因是「没找到」，先调 list_visible_objects "
                        "看一眼机器人现在到底认出了什么**，再把看到的东西报给"
                        "用户让他确认 —— 检测模型给同一个物体的类别并不稳定"
                        "（同一个灭火器可能这一分钟叫 fire extinguisher、"
                        "下一分钟叫 bottle），所以「没找到」往往是名字对不上，"
                        "而不是东西不在。"
                        "**任务目的明确时直接调这个就行**（「去沙发那边」"
                        "「跟着那个人」），用普通名字即可，不必先 "
                        "list_visible_objects —— 那一步在这里只是多一次往返。"
                    ),
                },
                "navigate_to_place": {
                    "params": ["tag_name"],
                    "required": ["tag_name"],
                    "description": (
                        "前往当前所选地图的标记地点。需要地图、有效定位和新鲜深度图；"
                        "返回 action_id，到达或失败时回调。"
                    ),
                },
                "rotate_to": {
                    "params": ["target", "continuous", "search", "actuator"],
                    "required": ["target"],
                    "description": (
                        "仅旋转对准或持续跟随视觉目标（不前进也不横移）。"
                        "单接 loco_servo 时输出 wz 控制机器人底盘旋转；"
                        "单接 head_servo 时输出 wy + wz 控制头部上下和左右旋转跟随；"
                        "同时接 loco_servo 与 head_servo 时可通过 actuator 选择 "
                        "auto（底盘水平+头部俯仰）/ head（仅转头，底盘不动）/ base（仅转底盘）。"
                        "默认 continuous=true 持续跟随直到调用 stop_navigation；"
                        "设为 continuous=false 时对准后即完成并回调。"
                    ),
                },
                "stop_navigation": {
                    "params": [],
                    "description": "停止导航或旋转跟随，放弃当前目标",
                },
                "pause": {"params": [], "description": "暂停，保留目标"},
                "resume": {"params": [], "description": "继续"},
                "config": {
                    "params": list(tuning_fields),
                    "description": (
                        "配置默认停止距离。"
                        "只更新填写的参数；配置保留到本进程后续"
                        "启动，容器重启后需由画布配置或 YAML 恢复。"
                    ),
                },
            },
            # Unlike the vla card, this one finishes: arriving is an answer.
            "x-completion": {
                "actions": ["navigate_to", "navigate_to_place", "rotate_to"],
                "timeout": acp_timeout_s,
            },
            "x-hooks": {
                "on_interrupt_all": {"action": "stop_navigation"},
                "on_interrupt_motion": {"action": "stop_navigation"},
            },
            "x-input-bindings": True,
            "x-is-dangerous": True,
            "x-resource": ["base"],
        },
        # agent-core submits schema defaults along with dialog values.
        # Tuning defaults must therefore reflect this card's startup YAML,
        # rather than overwrite it or copy a previous chassis's limits.
        "configSchema": {
            "type": "object",
            "properties": {
                "rate_hz": {
                    "type": "number",
                    "default": 10,
                    "description": "指令频率，Hz。会被下游的 max_hz 夹住",
                    "scope": "instance",
                },
                "obstacle_stop_m": {
                    "type": "number",
                    "default": cfg.get("obstacle_stop_m", 0.6),
                    "description": (
                        "正前方障碍近于这个距离就完全"
                        "不前进（米）。达到或超过到达"
                        "距离阈值时，目标可能先被当作"
                        "障碍挡停；请结合底盘实际外廓核对"
                    ),
                    "scope": "instance",
                },
                **{
                    key: {**spec, "scope": "instance"}
                    for key, spec in tuning_properties.items()
                },
            },
            "required": [],
        },
        # Declared rather than discovered after start — a card that names no
        # topic until it runs leaves a downstream card with "missing topic"
        # the moment this one fails to start, which reads like a wiring
        # problem on a canvas that is wired correctly.
        "topic_out": [
            {
                "topic": topic,
                "format": topic_format,
                "desc": "motus.control/1 twist 底盘主控速度流（接 loco_servo）",
            },
            {
                "topic": view_topic,
                "format": "image/jpeg",
                "desc": (
                    "这张卡片看到的与决定的：深度图、走廊、目标框与"
                    "距离、三个轴的指令。只给人看"
                ),
            },
            {
                "topic": head_topic,
                "format": head_topic_format,
                "desc": (
                    "头部协调角速度流（可选，接 head_servo，与 loco_servo "
                    "联动实现先转头找目标及避障中安全盯目标；也可单独接线做纯转头 rotate_to）"
                ),
            },
        ],
        "topic_in": [
            {
                "format": "data/json",
                "desc": "VOP 检测结果（视觉目标导航必需），可同时接入 visual_depth 的深度摘要",
            },
            {
                "format": "image/jpeg",
                "desc": (
                    "原始相机画面（可选）—— 只用于 view 叠加图：深度按"
                    "「机器人是否在对这里做反应」做透明度，压在真实画面上，"
                    "于是一眼能同时看到它看见了什么和它在反应什么"
                ),
            },
            {
                "format": "image/depth-zlib",
                "desc": "zlib 压缩深度图 640x480 uint16 mm（与深度摘要二选一，两路都接时优先深度图）",
            },
            {
                "format": "state/odom",
                "desc": "motus.odom/1（可选，接上才有卡死检测）",
            },
            {
                "format": "sensor/pointcloud",
                "desc": "激光雷达点云（可选，接 laser_scan 的 sensor/pointcloud 输出；提供水平 360° 避障并解锁大角度转头盯目标）",
            },
            {
                "format": "data/navigation-map",
                "desc": "地点导航所用的占据栅格地图、标点与实时地图定位（来自 pointcloud_slam）",
            },
        ],
    }]
