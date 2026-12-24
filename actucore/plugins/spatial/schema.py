"""MCP tool schema builder for ``spatial_action_sequence``."""

from __future__ import annotations

from typing import Iterable


def build_tool_schema(
    *,
    part_enum: Iterable[str] = ("all",),
    frame_enum: Iterable[str] = ("base", "relative"),
    custom_frame_enum: Iterable[str] = (),
    resources: Iterable[str] = (),
    cmd_topic: str = "/actucore/spatial_action_sequence/cmd",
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
            "内置 S 曲线平滑、Task-Space QP、严格分体隔离与 URDF 全链 CBF 自碰撞避让）。"
            "【调用原则】1) 先调 get_state 读当前位姿（position_m、zero_pose_position_m、pointing_dir_in_base、z_range_m、body_landmarks_m、reach_m）；"
            "2) 空间移动优先用 move 且**不要随意编造 quat_xyzw**（留空即 3-DoF 位置控制）；**放手自然下垂优先用 movej(part, target=[0,0,...], mode='absolute')**（直接归零该臂关节，绝不带动腰部；若用 move 则参考已按当前腰部姿态计算的 zero_pose_position_m）；"
            "3) 双臂同时动作（如左手画圆、右手画方）必须把多部位放进 execute 的 parallel 组（支持混合 move/arc/movej/look_at），不要串行交替；"
            "4) 调躯干/升降高度优先用 move 传 position:[null, null, z]（z 须在 z_range_m 内，勿锁死 X/Y）；"
            "5) 抬头/低头/转头优先用 look_at（target_m/target 传前方三维点，z 大=抬头、z 小=低头）；仅在明确关节方向（参考 axis_in_base）时用 movej。"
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
                    "default": 0.35,
                    "scope": "instance",
                    "description": "旋转关节跟踪误差阻挡阈值（rad，超限原地重锚报 blocked_by_contact，热更新）",
                },
                "following_error_m": {
                    "type": "number",
                    "default": 0.05,
                    "scope": "instance",
                    "description": "平移滑轨跟踪误差阻挡阈值（m，超限原地重锚报 blocked_by_contact，热更新）",
                },
                "collision_margin_m": {
                    "type": "number",
                    "default": 0.02,
                    "scope": "instance",
                    "description": "安全边距（米，仅重启生效）",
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
                        "interrupt",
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
                    "description": "可选速度倍率（默认 0.5，范围 0.05~1.0）",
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
                    "description": "只读查询全机空间状态（无需参数、不动真机）：返回 running、base_frame.axes（前后左右上下）、floor_z_m、body_landmarks_m，以及各 part 的 position_m、zero_pose_position_m（URDF 零位自然参考坐标）、pointing_dir_in_base（朝向单位向量）、z_range_m、controllable_axes、关节当前值/axis_in_base/limits。",
                },
                "move": {
                    "params": ["part", "frame", "motion", "position", "quat_xyzw", "speed"],
                    "description": "单步空间移动（严格只动所选 part，永不擅自动其他部件；不可达时返回 torso_adjustment_required+suggested_torso 或 out_of_reach+suggested_base_pose）：**一般动作留空 quat_xyzw 走 3-DoF**（勿编造四元数）；调躯干/升降高度传 [null,null,z]；part='all' 仅限 frame='relative'。",
                },
                "movej": {
                    "params": ["part", "target", "mode", "speed"],
                    "description": "关节空间直接目标（全量限位、自碰撞、躯干倾角与 CoM 稳定性预检）：仅在明确关节方向（对照 get_state() 的 axis_in_base 右手定则）或按 suggested_torso 调整时使用；调躯干高度优先用 move([null,null,z])，抬头/低头优先用 execute 的 look_at。",
                },
                "execute": {
                    "params": ["steps", "repeat", "ping_pong", "speed"],
                    "description": "执行动作序列（全量预检）：支持 move/movej/arc(pitch_m)/spline/wait/look_at/aperture/loop；多部件同时动作必须用 parallel 块（支持混用 move/arc/movej/look_at/aperture，如 {\"parallel\":[{\"type\":\"arc\",...},{\"type\":\"move\",...}]}）；仅循环局部动作时先写入场步再用 {\"type\":\"loop\",\"repeat\":-1,\"steps\":[...]} 包裹循环体；每步支持 frame/speed/stop_on_contact。",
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
            "x-completion": {"actions": ["move", "movej", "execute"], "timeout": 120},
            "x-hooks": {
                "on_interrupt_motion": {"action": "stop_motion"},
                "on_interrupt_all": {"action": "stop_motion"},
            },
            "x-is-dangerous": True,
            "x-resource": x_resources,
        },
    }
