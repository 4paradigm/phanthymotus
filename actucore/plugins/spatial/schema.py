"""MCP tool schema builder for ``spatial_action_sequence``."""

from __future__ import annotations

from typing import Iterable

ACP_COMPLETION_TIMEOUT_S = 120
MAX_SPEED_SCALE = 0.8
DEFAULT_FOLLOWING_ERROR_RAD = 0.26
DEFAULT_FOLLOWING_ERROR_M = 0.05


def _workspace_bounds_default(
    workspace_bounds_m: dict[str, tuple[float | None, float | None]] | None,
) -> dict[str, list[float | None]]:
    wb = workspace_bounds_m or {}
    return {
        axis: [wb.get(axis, (None, None))[0], wb.get(axis, (None, None))[1]]
        for axis in ("x", "y", "z")
    }


def build_tool_schema(
    *,
    part_enum: Iterable[str] = ("all",),
    frame_enum: Iterable[str] = ("base", "relative"),
    resources: Iterable[str] = (),
    cmd_topic: str = "/actucore/spatial_action_sequence/cmd",
    collision_margin_m: float = 0.02,
    urdf_topic: str = "",
    workspace_bounds_m: dict[str, tuple[float | None, float | None]] | None = None,
) -> dict:
    parts = list(dict.fromkeys(["all", *[str(p) for p in part_enum if p]]))
    frames = list(dict.fromkeys(["base", "relative", *[str(f) for f in frame_enum if f]]))
    x_resources = list(dict.fromkeys([str(r) for r in resources if r]))
    wb_default = _workspace_bounds_default(workspace_bounds_m)

    return {
        "name": "action_sequence",
        "type": "processor",
        "description": (
            "通用空间动作控制卡片（Space → Control，基于 URDF 自动适配任意串联/多链构型，"
            "内置 PCHIP C1 平滑、Task-Space QP、分链隔离与全链 CBF 自碰撞/三维围栏保护）。"
            "【调用原则】1) 先调 get_state 读当前运动状态（motion_status）、坐标系（base_frame.axes、frames、workspace_bounds_m）、链锚点（chain_landmarks_m）及各 part 状态（parent_part、position_m、position_in_frames、offset_from_home_m、at_home、home_joints/home_position_m、reach_m、z_range_m、aim_azimuth_deg/aim_elevation_deg、normalized_value）；需要逐关节 axis_in_base/limits 做 movej 时传 include_joints=true；"
            "2) 任意部件复位到自然姿态时**不要硬写 0，也不要用 base 绝对坐标**，直接用 movej(part, target=该部件的 home_joints, mode='absolute')，严格只动该部件绝不带动上游共享链；"
            "3) 空间移动优先用 move 且**一般留空 quat_xyzw 走 3-DoF**（勿编造四元数）；task_kind='look_at' 部件转向/看向任意方向或点位**一律用 move(part, frame='base', position=[x,y,z])**（按 base_frame.axes 如 +x 前/+y 左/+z 上填目标点，由 URDF 自动解算方向与限位，切勿改用 movej 猜测或复用历史关节正负号，方向对照 aim_azimuth_deg 左正、aim_elevation_deg 上正）；用机械臂指向超出臂展的远处目标 p_target 时，从 get_state() 取该臂根部锚点 p_root（chain_landmarks_m）与 reach_m，沿射线取 p_root + 0.75 * reach_m * unit(p_target - p_root) 下发 move（落在单臂臂展内，方向准确且不触发上游躯干联动）；若 frames 含动态参考系，可在对应参考系下直接参考 position_in_frames[frame] 下发相对坐标；"
            "4) 多部件同时动作放进 execute 的 parallel 块（支持混用 move/arc/movej/aperture，其中 move 按部件 task_kind 自动走位姿或注视），仅循环局部动作时先写入场步再用 {\"type\":\"loop\",\"repeat\":-1,\"steps\":[...]} 包裹循环体；"
            "5) 单轴/受限轴部件（查看 controllable_axes）对不可控轴传 null；task_kind='aperture' 部件用 execute 中的 aperture 步骤。"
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
                "workspace_bounds_m": {
                    "type": "object",
                    "default": wb_default,
                    "scope": "instance",
                    "description": "三维安全空间（base_link 坐标系，米；标准字典 {\"x\":[min,max],\"y\":[min,max],\"z\":[min,max]}，不限填 null，z[0] 留空回退驱动 floor_z_m，热更新）",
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
                        "interrupt",
                    ],
                },
                "include_joints": {
                    "type": "boolean",
                    "default": False,
                    "description": "get_state 是否附带逐关节详情（value/unit/axis_in_base/limits）；默认 false 返回精简摘要，需 movej 关节微调时传 true",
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
                "position": {
                    "type": "array",
                    "description": "空间坐标 [x,y,z]（米，支持 null 轴通配如 [null,null,1.05]）",
                },
                "quat_xyzw": {
                    "type": "array",
                    "description": "可选四元数 [qx,qy,qz,qw]（一般动作一律留空走 3-DoF；仅端水/保持工具朝向平移等明确需要锁姿时才传 [0,0,0,1]）",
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
                    "description": "动作序列 JSON（每步必填 type；双臂同步用 {\"parallel\":[{\"type\":\"arc\",...},{\"type\":\"move\",...}]}；仅循环部分动作时前面放抬手入场步，循环体用 {\"type\":\"loop\",\"repeat\":-1,\"steps\":[...]} 包裹；注意 execute 内每步的 frame='relative' 都是相对【上一步终点】累加，不是相对序列起点，抬手后循环摆动只写摆动增量勿重复写抬高量）",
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
            },
            "x-action-params": {
                "get_state": {
                    "params": ["include_joints"],
                    "description": "只读查询全机空间状态（不动真机）：默认返回精简摘要（running、motion_status、base_frame.axes、workspace_bounds_m、frames、chain_landmarks_m 及各 part 位姿/home_joints/reach_m/aim/joint_names）；需逐关节 value/axis_in_base/limits 做 movej 微调时传 include_joints=true。",
                },
                "move": {
                    "params": ["part", "frame", "position", "quat_xyzw", "speed"],
                    "description": "单步空间移动（严格只动所选 part，不擅自动上游共享链；自动选直线/关节路径，遇自碰撞自动 Bi-RRT 绕障；不可达时返回 parent_part_adjustment_required+suggested_parent_adjustment 或 out_of_reach+shortfall_vec_m）：一般动作留空 quat_xyzw 走 3-DoF；task_kind='look_at' 部件转向或注视任意方向/点位**必须用 move(part, frame='base', position=[x,y,z])**（按 base_frame.axes 传目标点即可自动解算并限幅，勿改用 movej 猜测关节正负号）；受限轴部件对不可控轴传 null；part='all' 仅限 frame='relative'。",
                },
                "movej": {
                    "params": ["part", "target", "mode", "speed"],
                    "description": "关节空间直接目标（全量限位、自碰撞、三维围栏、上游倾角与 CoM 稳定性预检）：适用于自然复位（target=home_joints）、按 suggested_parent_adjustment 调整上游部件，或对照 get_state(include_joints=true) 的 joints.axis_in_base 做精确关节微调（对 task_kind='look_at' 部件仅用于 target=home_joints 复位或用户明确指定关节角，看向方向请一律用 move）。",
                },
                "execute": {
                    "params": ["steps", "repeat", "ping_pong", "speed"],
                    "description": "执行动作序列（全量预检）：支持 move/movej/arc(pitch_m)/spline/wait/aperture/loop（其中 move 按部件 task_kind 自动走位姿或注视）；多部件同时动作必须用 parallel 块（支持混用 move/arc/movej/aperture）；仅循环局部动作时先写入场步再用 {\"type\":\"loop\",\"repeat\":-1,\"steps\":[...]} 包裹循环体；相邻同速非 wait/非 stop_on_contact 步骤自动圆角平滑过渡（若需严格停驻中间点请在步骤间插 wait）；注意每步 frame='relative' 均相对【上一步终点】增量叠加（例如先 relative 抬手 [0,0,0.3] 后，循环左右摆应写 [0,-0.1,0]/[0,0.1,0] 而不是重复写 0.3）；精细直线操作可在 move 步骤显式传 \"motion\":\"linear\"。",
                },
                "stop_motion": {
                    "params": ["part"],
                    "description": "平滑停止当前序列/循环/跟随并保持当前姿态；part 默认 'all'，不触发全机急停。",
                },
            },
            "x-completion": {"actions": ["move", "movej", "execute"], "timeout": ACP_COMPLETION_TIMEOUT_S},
            "x-hooks": {
                "on_interrupt_motion": {"action": "interrupt"},
                "on_interrupt_all": {"action": "interrupt"},
            },
            "x-is-dangerous": True,
            "x-resource": x_resources,
        },
    }
