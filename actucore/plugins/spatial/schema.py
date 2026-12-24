"""MCP tool schema builder for ``spatial_action_sequence``."""

from __future__ import annotations

from typing import Iterable


def build_tool_schema(
    *,
    part_enum: Iterable[str] = ("all",),
    frame_enum: Iterable[str] = ("base", "relative"),
    custom_frame_enum: Iterable[str] = (),
    cmd_topic: str = "/actucore/spatial_action_sequence/cmd",
    state_topic: str = "/actucore/spatial_action_sequence/state",
) -> dict:
    parts = list(dict.fromkeys(["all", *[str(p) for p in part_enum if p]]))
    frames = list(dict.fromkeys(["base", "relative", *[str(f) for f in frame_enum if f]]))
    parents = list(dict.fromkeys(["base", *[str(f) for f in custom_frame_enum if f]]))
    removable = list(dict.fromkeys([str(f) for f in custom_frame_enum if f]))

    return {
        "name": "action_sequence",
        "type": "processor",
        "description": (
            "通用全身空间动作控制卡片（Space → Control，支持单/双臂、垂直滑轨/旋转腰腿/头部/夹爪自动协同与外部参考系，"
            "内置 S 曲线平滑、量纲归一化 Task-Space QP 与 URDF 全链 CBF 自碰撞避让）：将三维空间目标、动作序列或关节目标转换为底层控制。"
            "提供 7 个动作：get_state、move、movej、execute、stop_motion、set_frame、remove_frame。"
            "位置单位米，姿态为单位四元数 [qx, qy, qz, qw]，速度默认 1.0；base 轴向以 get_state().base_frame.axes 为准。"
        ),
        "topic_in": [
            {"format": "sensor/skeleton", "desc": "接 joints 全身实时关节状态（必需，通过连线传入绝对话题）"},
            {
                "format": "control/eef",
                "desc": (
                    "可选：motus.control/1 全可动部件实时流（默认 frame=base，强制 obs_stamp_ms）；"
                    "支持多部件 tasks:{left_arm,right_arm,torso,head,right_gripper}（pose/velocity/delta/look_at/aperture/joint），"
                    "向后兼容旧单臂格式（缺省 part 回退默认臂）"
                ),
            },
        ],
        "topic_out": [
            {"topic": cmd_topic, "format": "control/joint"},
            {"topic": state_topic, "format": "data/json"},
        ],
        "configSchema": {
            "type": "object",
            "properties": {
                "assist_scope": {
                    "type": "string",
                    "default": "upper_body",
                    "enum": ["local_only", "upper_body", "whole_body"],
                    "scope": "instance",
                    "description": "全局默认与最高安全上限（动作级仅可向下收紧，热更新）",
                },
                "following_error_rad": {
                    "type": "number",
                    "default": 0.35,
                    "scope": "instance",
                    "description": "旋转关节跟踪误差阻挡阈值（rad，超限原地重锚报 blocked_by_contact，热更新）",
                },
                "following_error_m": {
                    "type": "number",
                    "default": 0.02,
                    "scope": "instance",
                    "description": "平移滑轨跟踪误差阻挡阈值（m，超限原地重锚报 blocked_by_contact，热更新）",
                },
                "workspace_z_min_m": {
                    "type": ["number", "null"],
                    "default": None,
                    "scope": "instance",
                    "description": "可选桌面防撞高度（米，仅重启生效）",
                },
                "self_collision_check": {
                    "type": "boolean",
                    "default": True,
                    "scope": "instance",
                    "description": "URDF 全链自碰撞预检与 CBF 避让（仅重启生效）",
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
                        "interrupt",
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
                    "enum": parts,
                    "description": "自动加载可动部件（move 选 all 仅限 frame=relative）",
                },
                "frame": {
                    "type": "string",
                    "enum": frames,
                    "description": "参考系（base / relative / 已注册外部系）",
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
                    "description": "动作序列 JSON（每步必填 type，例：[{\"type\":\"move\",\"part\":\"right_arm\",\"frame\":\"base\",\"position\":[0.4,-0.2,1.0]}]；并发用 [...] 或 {\"parallel\":[...]}）",
                },
                "repeat": {
                    "type": "integer",
                    "default": 1,
                    "description": "重复次数（默认 1，-1 持续循环）",
                },
                "ping_pong": {
                    "type": "string",
                    "enum": ["false", "true"],
                    "description": "是否沿路径原路往返",
                },
                "speed": {
                    "type": "number",
                    "description": "可选速度倍率（默认 1.0，放慢填 0.1~1.0）",
                },
                "name": {
                    "type": "string",
                    "description": "新外部参考系名（会话内存态，重启自动清空）",
                },
                "parent": {
                    "type": "string",
                    "enum": parents,
                    "description": "父参考系（默认 base）",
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
                    "enum": removable if removable else ["(none)"],
                    "description": "要删除的自定义外部参考系名",
                },
            },
            "x-action-params": {
                "get_state": {
                    "params": [],
                    "description": "只读查询全机空间状态（无需参数、不动真机）：返回 base_frame.axes、assist_scope 上限、所有 parts 位姿/controllable_axes/关节列表/可达边界、body_landmarks_m 与当前会话 frames。",
                },
                "move": {
                    "params": ["part", "frame", "motion", "position", "quat_xyzw", "speed"],
                    "description": "单步空间移动（全量预检，失败返回可行动诊断如 suggested_base_pose；API 可传 dry_run、stop_on_contact、assist_scope）：part='all' 仅限 frame='relative'；position 支持 null 轴通配；quat_xyzw 留空为 3-DoF。",
                },
                "movej": {
                    "params": ["part", "target", "mode", "speed"],
                    "description": "关节空间直接目标（全量限位与自碰撞预检，API 可传 dry_run）：target 只收 {\"关节名\":值} 或 [q1,q2,...]（单位 m/rad，支持 null 保持）；mode 选 absolute / relative。",
                },
                "execute": {
                    "params": ["steps", "repeat", "ping_pong", "speed"],
                    "description": "执行动作序列（全量预检，API 可传 dry_run）：支持 move/movej/arc(pitch_m)/spline/wait/look_at/aperture；并发简写 [a,b] 或 {\"parallel\":[a,b],\"lock_relative_pose\":true}；每步支持 frame/speed/assist_scope/stop_on_contact。",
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
            "x-resource": ["whole_body"],
        },
    }
