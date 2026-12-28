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
    resources: Iterable[str] = (),
    cmd_topic: str = "/actucore/spatial_action_sequence/cmd",
    self_collision_check: bool = True,
    collision_margin_m: float = 0.02,
    urdf_topic: str = "",
    workspace_bounds_m: dict[str, tuple[float | None, float | None]] | None = None,
) -> dict:
    parts = list(dict.fromkeys(["all", *[str(p) for p in part_enum if p]]))
    frames = list(dict.fromkeys(["base", "relative", *[str(f) for f in frame_enum if f]]))
    x_resources = list(dict.fromkeys([str(r) for r in resources if r]))
    wb = workspace_bounds_m or {}
    x_lo, x_hi = wb.get("x", (None, None))
    y_lo, y_hi = wb.get("y", (None, None))
    z_lo, z_hi = wb.get("z", (None, None))

    return {
        "name": "action_sequence",
        "type": "processor",
        "description": (
            "通用空间动作控制卡片（Space → Control，基于 URDF 自动适配任意串联/多链构型，"
            "内置 PCHIP C1 平滑、Task-Space QP、分链隔离与全链 CBF 自碰撞/三维围栏保护）。"
            "【调用原则】1) 先调 get_state 读当前运动状态（motion_status）、坐标系（base_frame.axes、frames、workspace_bounds_m）、链锚点（chain_landmarks_m）及各 part 状态（parent_part、position_m、position_in_frames、offset_from_home_m、at_home、home_joints/home_position_m、reach_m、z_range_m、aim_azimuth_deg/aim_elevation_deg、normalized_value、joints.axis_in_base/limits）；"
            "2) 任意部件复位到自然姿态时**不要硬写 0，也不要用 base 绝对坐标**，直接用 movej(part, target=该部件的 home_joints, mode='absolute')，严格只动该部件绝不带动上游共享链；"
            "3) 空间移动优先用 move 且**一般留空 quat_xyzw 走 3-DoF**（勿编造四元数）；若 frames 含动态参考系，可在对应参考系下直接参考 position_in_frames[frame] 下发相对坐标；"
            "4) 多部件同时动作放进 execute 的 parallel 块（支持混用 move/arc/movej/look_at/aperture），仅循环局部动作时先写入场步再用 {\"type\":\"loop\",\"repeat\":-1,\"steps\":[...]} 包裹循环体；"
            "5) 单轴/受限轴部件（查看 controllable_axes）对不可控轴传 null；task_kind='look_at' 部件用 look_at 传三维目标点（方向对照 aim_azimuth_deg 左正、aim_elevation_deg 上正）；task_kind='aperture' 部件用 aperture。"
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
                "workspace_x_min_m": {
                    "type": "number",
                    "default": x_lo,
                    "scope": "instance",
                    "description": "安全空间 X 下界（m，base_link 坐标系，留空不限）",
                },
                "workspace_x_max_m": {
                    "type": "number",
                    "default": x_hi,
                    "scope": "instance",
                    "description": "安全空间 X 上界（m，base_link 坐标系，留空不限）",
                },
                "workspace_y_min_m": {
                    "type": "number",
                    "default": y_lo,
                    "scope": "instance",
                    "description": "安全空间 Y 下界（m，base_link 坐标系，留空不限）",
                },
                "workspace_y_max_m": {
                    "type": "number",
                    "default": y_hi,
                    "scope": "instance",
                    "description": "安全空间 Y 上界（m，base_link 坐标系，留空不限）",
                },
                "workspace_z_min_m": {
                    "type": "number",
                    "default": z_lo,
                    "scope": "instance",
                    "description": "安全空间 Z 下界（m，base_link 坐标系，留空回退驱动 floor_z_m）",
                },
                "workspace_z_max_m": {
                    "type": "number",
                    "default": z_hi,
                    "scope": "instance",
                    "description": "安全空间 Z 上界（m，base_link 坐标系，留空不限）",
                },
                "self_collision_check": {
                    "type": "boolean",
                    "default": self_collision_check,
                    "scope": "instance",
                    "description": "URDF 自碰撞预检与避让开关（仅重启生效）",
                },
                "collision_margin_m": {
                    "type": "number",
                    "default": collision_margin_m,
                    "scope": "instance",
                    "description": "连杆之间最小安全边距（m，仅重启生效）",
                },
                "urdf_topic": {
                    "type": "string",
                    "default": urdf_topic,
                    "scope": "instance",
                    "description": "可选覆盖 URDF 话题（留空则自动从下游 control_interface.urdf_topic 拉取，仅重启生效）",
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
                    "description": f"参考系（当前可选：{', '.join(frames)}）",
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
                    "description": "接触探测模式（仅 move 与 execute 单步生效，movej 不适用）：true 时跟踪误差超限按探测到位正常完成，false 报 blocked_by_contact",
                },
            },
            "x-action-params": {
                "get_state": {
                    "params": [],
                    "description": "只读查询全机空间状态（无需参数、不动真机）：返回 running、motion_status（当前 idle/trajectory/looping/stream 及活动部件）、base_frame.axes、workspace_bounds_m、frames（含动态参考系）、chain_landmarks_m，以及各 part 的 tip_link（受控末端连杆名）、parent_part、task_kind、position_m、position_in_frames、offset_from_home_m、at_home、home_joints/home_position_m、aim_azimuth_deg/aim_elevation_deg、normalized_value、z_range_m、reach_m、controllable_axes 及关节状态。",
                },
                "move": {
                    "params": ["part", "frame", "motion", "position", "quat_xyzw", "speed"],
                    "description": "单步空间移动（严格只动所选 part，不擅自动上游共享链；不可达时返回 parent_part_adjustment_required+suggested_parent_adjustment 或 out_of_reach+shortfall_vec_m）：一般动作留空 quat_xyzw 走 3-DoF；受限轴部件对不可控轴传 null（如 [null,null,z]）；part='all' 仅限 frame='relative'；如需 dry_run 预检或 stop_on_contact 接触探测请使用 execute。",
                },
                "movej": {
                    "params": ["part", "target", "mode", "speed", "dry_run"],
                    "description": "关节空间直接目标（全量限位、自碰撞、三维围栏、上游倾角与 CoM 稳定性预检）：适用于自然复位（target=home_joints）、按 suggested_parent_adjustment 调整上游部件，或对照 joints.axis_in_base 做精确关节微调；传 dry_run=true 可只预检。",
                },
                "execute": {
                    "params": ["steps", "repeat", "ping_pong", "speed", "dry_run"],
                    "description": "执行动作序列（全量预检）：支持 move/movej/arc(pitch_m)/spline/wait/look_at/aperture/loop；多部件同时动作必须用 parallel 块（支持混用 move/arc/movej/look_at/aperture，如 {\"parallel\":[{\"type\":\"arc\",...},{\"type\":\"move\",...}]}）；仅循环局部动作时先写入场步再用 {\"type\":\"loop\",\"repeat\":-1,\"steps\":[...]} 包裹循环体；每步支持 frame/speed/stop_on_contact，顶层支持 dry_run=true 预检。",
                },
                "stop_motion": {
                    "params": ["part"],
                    "description": "平滑停止当前序列/循环/跟随并保持当前姿态；part 默认 'all'，不触发全机急停。",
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
