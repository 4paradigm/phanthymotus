"""MCP tool schema builder for ``spatial_action_sequence``."""

from __future__ import annotations

from typing import Iterable

ACP_COMPLETION_TIMEOUT_S = 120
MAX_SPEED_SCALE = 0.8
DEFAULT_FOLLOWING_ERROR_RAD = 0.26
DEFAULT_FOLLOWING_ERROR_M = 0.05


def build_tool_schema(
    *,
    part_enum: Iterable[str] = ("all",),
    frame_enum: Iterable[str] = ("base", "relative"),
    custom_frame_enum: Iterable[str] = (),
    resources: Iterable[str] = (),
    cmd_topic: str = "/actucore/spatial_action_sequence/cmd",
    following_error_rad: float = DEFAULT_FOLLOWING_ERROR_RAD,
    following_error_m: float = DEFAULT_FOLLOWING_ERROR_M,
) -> dict:
    parts = list(dict.fromkeys(["all", *[str(p) for p in part_enum if p]]))
    frames = list(dict.fromkeys(["base", "relative", *[str(f) for f in frame_enum if f]]))
    parents = list(dict.fromkeys(["base", *[str(f) for f in custom_frame_enum if f]]))
    removable = list(dict.fromkeys([str(f) for f in custom_frame_enum if f]))
    x_resources = list(dict.fromkeys([str(r) for r in resources if r])) or ["arm"]

    return {
        "name": "action_sequence",
        "type": "processor",
        "description": (
            "通用全身空间动作控制卡片（Space → Control，自动适配单/双臂、垂直滑轨/旋转腰腿/头部/夹爪等 URDF 构型，"
            "内置 PCHIP C1 平滑、Task-Space QP、严格分体隔离与 URDF 全链 CBF 自碰撞避让）。"
            "【调用原则】1) 先调 get_state 读当前位姿（position_m、home_joints/home_position_m、pointing_dir_in_base、z_range_m、body_landmarks_m、reach_m、frames）；"
            "2) 任意部件（手臂/头/腰/夹爪）自然复位/放下时**不要硬写 0，也不要用 base 绝对坐标**，直接用 movej(part, target=该部件的 home_joints, mode='absolute')，严格只动该部件绝不带动腰部或其他关节；"
            "3) 空间移动优先用 move 且**不要随意编造 quat_xyzw**（留空即 3-DoF）；若 frames 中存在动态躯干系（如 torso），在蹲姿/转腰状态下做胸前相对动作优先选 frame='torso' 与腰部解耦；"
            "4) 双臂同时动作（如左手画圆、右手画方）必须放进 execute 的 parallel 块（支持混用 move/arc/movej/look_at），仅循环局部图案时先写入场步再用 {\"type\":\"loop\",\"repeat\":-1,\"steps\":[...]} 包裹循环体；"
            "5) 调躯干/升降高度用 move 传 position:[null, null, z]（z 在 z_range_m 内）；抬头/低头/转头用 look_at（target_m/target 传前方三维点，z 大=抬头、z 小=低头）。"
        ),
        "topic_in": [
            {"format": "sensor/skeleton", "desc": "接 joints 全身实时关节状态（必需，通过连线传入绝对话题）"},
            {
                "format": "control/eef",
                "desc": (
                    "可选：motus.control/1 全可动部件实时流（默认 frame=base，强制 obs_stamp_ms）；"
                    "支持多部件 tasks:{<part>: {...}}（pose/velocity/delta/look_at/aperture/joint），"
                    "并兼容标准单臂 eef_pose values 7 维位姿消息"
                ),
            },
        ],
        "topic_out": [
            {"topic": cmd_topic, "format": "control/joint"},
        ],
        "configSchema": {
            "type": "object",
            "properties": {
                "following_error_rad": {
                    "type": "number",
                    "default": following_error_rad,
                    "scope": "instance",
                    "description": "旋转关节跟踪误差阻挡阈值（rad，超限原地重锚报 blocked_by_contact，热更新）",
                },
                "following_error_m": {
                    "type": "number",
                    "default": following_error_m,
                    "scope": "instance",
                    "description": "平移滑轨跟踪误差阻挡阈值（m，超限原地重锚报 blocked_by_contact，热更新）",
                },
                "urdf_topic": {
                    "type": "string",
                    "default": "",
                    "scope": "instance",
                    "description": "可选覆盖下游 URDF 话题（默认从下游 control_interface.urdf_topic 自动拉取，仅重启生效）",
                },
            },
        },
        "inputSchema": {
            "type": "object",
            "required": ["action"],
            "properties": {
                "action": {
                    "type": "string",
                    "enum": [
                        "start",
                        "stop",
                        "info",
                        "config",
                        "get_state",
                        "move",
                        "movej",
                        "execute",
                        "stop_motion",
                        "set_frame",
                        "remove_frame",
                    ],
                },
                "part": {
                    "type": "string",
                    **({"enum": parts} if len(parts) > 1 else {}),
                    "description": f"可动部件名（当前：{', '.join(parts)}，完整列表以 get_state().parts 为准；move 选 all 仅限 frame=relative）",
                },
                "frame": {
                    "type": "string",
                    "enum": frames,
                    "description": f"参考系（{', '.join(frames)} 或 set_frame 注册的外部系）",
                },
                "motion": {
                    "type": "string",
                    "enum": ["auto", "joint", "linear", "avoid"],
                    "description": "轨迹模式：auto 自动 / joint 关节插补 / linear 直线 / avoid 主动绕障",
                },
                "position": {
                    "type": "array",
                    "description": "空间坐标 [x,y,z]（米，支持 null 轴通配如 [null,null,1.05]）",
                },
                "quat_xyzw": {
                    "type": "array",
                    "description": "可选四元数 [qx,qy,qz,qw]（留空 3-DoF；relative 传 [0,0,0,1] 锁姿平移）",
                },
                "target": {
                    "type": "object",
                    "description": "纯关节目标：{\"关节名\": 值} 或 [q1,q2,...]（单位 m/rad，支持 null 保持）",
                },
                "mode": {
                    "type": "string",
                    "enum": ["absolute", "relative"],
                    "description": "movej 模式：absolute 绝对目标 / relative 相对增量微调",
                },
                "steps": {
                    "type": "array",
                    "description": "动作序列 JSON（每步必填 type；双臂同步用 {\"parallel\":[{\"type\":\"arc\",...},{\"type\":\"move\",...}]}；仅循环部分动作时前面放抬手入场步，循环体用 {\"type\":\"loop\",\"repeat\":-1,\"steps\":[...]} 包裹，避免把入场路径也重复）",
                },
                "repeat": {
                    "type": "integer",
                    "default": 1,
                    "description": "重复次数（默认 1，正整数；-1 表示持续循环直至 stop_motion）",
                },
                "ping_pong": {
                    "type": "boolean",
                    "default": False,
                    "description": "是否沿路径原路往返",
                },
                "speed": {
                    "type": "number",
                    "default": 0.5,
                    "minimum": 0.05,
                    "maximum": MAX_SPEED_SCALE,
                    "description": f"可选速度倍率（默认 0.5，范围 0.05~{MAX_SPEED_SCALE}，保证自由空间伺服滞后低于接触守护阈值）",
                },
                "dry_run": {
                    "type": "boolean",
                    "default": False,
                    "description": "仅规划预检不驱动真机（返回可达性/碰撞余量/预计耗时）",
                },
                "stop_on_contact": {
                    "type": "boolean",
                    "default": False,
                    "description": "接触探测模式：true 时跟踪误差超限按探测到位正常完成，false 报 blocked_by_contact",
                },
                "name": {
                    "type": "string",
                    "description": "新外部参考系名（会话内存态，重启自动清空）",
                },
                "parent": {
                    "type": "string",
                    "enum": parents,
                    "description": f"父参考系（默认 base，可选：{', '.join(parents)}）",
                },
                "translation_m": {
                    "type": "array",
                    "description": "平移 [x, y, z]（米）",
                },
                "rotation_quat_xyzw": {
                    "type": "array",
                    "default": [0.0, 0.0, 0.0, 1.0],
                    "description": "单位四元数 [qx, qy, qz, qw]",
                },
                "frame_name": {
                    "type": "string",
                    **({"enum": removable} if removable else {}),
                    "description": f"要删除的自定义外部参考系名（当前：{', '.join(removable) if removable else '无'}）",
                },
            },
            "x-action-params": {
                "get_state": {
                    "params": [],
                    "description": "只读查询全机空间状态（无需参数、不动真机）：返回 running、base_frame.axes、floor_z_m、frames（含动态躯干系如 torso）、body_landmarks_m（含各臂肩/肘/末端），以及各 part 的 position_m、home_joints/home_source/home_position_m（按驱动声明 > 上电实测 > URDF 兜底自动解析，绝非硬编码 0）、pointing_dir_in_base、z_range_m、reach_m、关节当前值/axis_in_base/limits。",
                },
                "move": {
                    "params": ["part", "frame", "motion", "position", "quat_xyzw", "speed", "dry_run", "stop_on_contact"],
                    "description": "单步空间移动（严格只动所选 part，永不擅自动其他部件；不可达时返回 torso_adjustment_required+suggested_torso 或 out_of_reach+suggested_base_pose）：**一般动作留空 quat_xyzw 走 3-DoF**（勿编造四元数）；调躯干/升降高度传 [null,null,z]；part='all' 仅限 frame='relative'；传 dry_run=true 可只预检不运动。",
                },
                "movej": {
                    "params": ["part", "target", "mode", "speed", "dry_run"],
                    "description": "关节空间直接目标（全量限位、自碰撞、躯干倾角与 CoM 稳定性预检）：仅在明确关节方向（对照 get_state() 的 axis_in_base 右手定则）或按 suggested_torso 调整时使用；调躯干高度优先用 move([null,null,z])，抬头/低头优先用 execute 的 look_at；传 dry_run=true 可只预检。",
                },
                "execute": {
                    "params": ["steps", "repeat", "ping_pong", "speed", "dry_run"],
                    "description": "执行动作序列（全量预检）：支持 move/movej/arc(pitch_m)/spline/wait/look_at/aperture/loop；多部件同时动作必须用 parallel 块（支持混用 move/arc/movej/look_at/aperture，如 {\"parallel\":[{\"type\":\"arc\",...},{\"type\":\"move\",...}]}）；仅循环局部动作时先写入场步再用 {\"type\":\"loop\",\"repeat\":-1,\"steps\":[...]} 包裹循环体；每步支持 frame/speed/stop_on_contact，顶层支持 dry_run=true 预检。",
                },
                "stop_motion": {
                    "params": ["part"],
                    "description": "平滑停止当前序列/循环/跟随并保持当前姿态；part 默认 'all'，不触发全机急停。",
                },
                "set_frame": {
                    "params": ["name", "parent", "translation_m", "rotation_quat_xyzw"],
                    "description": "注册或更新当前会话外部参考系（内存态，重启自动清空防过期外参）。",
                },
                "remove_frame": {
                    "params": ["frame_name"],
                    "description": "删除自定义外部参考系（内置 base 与 relative 不可删除）。",
                },
            },
            "x-completion": {"actions": ["move", "movej", "execute"], "timeout": ACP_COMPLETION_TIMEOUT_S},
            "x-hooks": {
                "on_interrupt_motion": {"action": "stop_motion"},
                "on_interrupt_all": {"action": "stop_motion"},
            },
            "x-is-dangerous": True,
            "x-resource": x_resources,
        },
    }
