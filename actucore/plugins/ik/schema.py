"""IK 卡片 MCP 工具与配置 Schema 定义。"""

from __future__ import annotations


def build_ik_tools(
    *,
    arm_names: list[str],
    topic: str,
    pose_topic: str,
    resources: list[str],
    acp_timeout_s: int,
) -> list[dict]:
    arm_prop: dict = {
        "type": "string",
        "description": (
            f"单臂模式臂名（当前可用：{arm_names}；也支持 left/right/左臂/右臂，缺省为默认臂）。"
            "与 arms 二选一：单臂动作传 arm + 对应目标字段，多臂同步请改传 arms"
            if arm_names
            else "单臂模式臂名（移动前先无参调用 get_pose 获取全部可用机械臂名称；也支持 left/right/左臂/右臂）。"
            "与 arms 二选一：单臂动作传 arm + 对应目标字段，多臂同步请改传 arms"
        ),
    }
    return [{
        "name": "ik",
        "type": "processor",
        "multiInstance": False,
        "description": (
            "通用机械臂逆运动学（IK）与关节轨迹控制卡片（支持自动自碰撞避让与预检、S 曲线平滑及多臂同步）："
            "可通过 get_pose 查询可用臂名、base_link 坐标参考、当前关节角/旋转轴/限位、推荐参考位姿与全身地标。"
            "支持五类运动控制：move_to（点到点到位）、move_by（相对微调）、move_arc（圆弧/整圆）、"
            "execute_sequence（多点折线或异构多臂同步）、move_joints（按关节角直控或同步复位到 rest_joints_deg）。"
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": [
                        "start", "stop", "info", "config",
                        "get_pose", "move_to", "move_by", "move_arc", "move_joints",
                        "execute_sequence", "stop_motion", "interrupt",
                    ],
                },
                "joints": {
                    "type": "array",
                    "items": {"type": "number"},
                    "description": "可选关节角列表（弧度，用于 get_pose 离线正解查询；缺省用当前实时角，与 at_stamp_ms 互斥）",
                },
                "at_stamp_ms": {
                    "type": "integer",
                    "description": "可选历史毫秒时间戳（用于 get_pose 在 256 帧实时关节历史环中线性插值对齐视觉曝光时刻，与 joints 互斥）",
                },
                "arm": arm_prop,
                "pose": {
                    "type": "array",
                    "items": {"type": "number"},
                    "description": (
                        "目标末端位姿（米，base_link 系 +X前/+Y左/+Z上）：优先传 3 维 [x,y,z]（仅控位置，不限手腕朝向）；"
                        "需控手腕朝向时传 7 维 [x,y,z,qx,qy,qz,qw]（qw 在最后，无旋转为 [0,0,0,1]）"
                    ),
                },
                "poses": {
                    "type": "array",
                    "items": {"type": "array", "items": {"type": "number"}},
                    "description": (
                        "目标末端位姿序列（米），仅需传关键顶点（内部自动 2cm 直线插值与拐角平滑）；"
                        "每项为 3 维 [x,y,z] 或 7 维 [x,y,z,qx,qy,qz,qw]（qw 在最后）"
                    ),
                },
                "dx": {"type": "number", "description": "相对当前末端前后位移增量（米，+X 向前）"},
                "dy": {"type": "number", "description": "相对当前末端左右位移增量（米，+Y 向左）"},
                "dz": {"type": "number", "description": "相对当前末端上下位移增量（米，+Z 向上）"},
                "droll": {"type": "number", "description": "相对当前末端绕 X 轴旋转增量（弧度）"},
                "dpitch": {"type": "number", "description": "相对当前末端绕 Y 轴旋转增量（弧度）"},
                "dyaw": {"type": "number", "description": "相对当前末端绕 Z 轴旋转增量（弧度）"},
                "keep_orientation": {
                    "type": "boolean",
                    "description": "move_by 仅平移时是否锁定手腕朝向（默认 false，自由适配更易收敛）",
                },
                "seed": {
                    "type": "array",
                    "items": {"type": "number"},
                    "description": "可选初值关节角（弧度，缺省自动用当前实时/在途角）",
                },
                "extra_joints": {
                    "type": "object",
                    "description": "链上非活跃关节的当前角度映射（如腰部关节，弧度）",
                },
                "connect_from_current": {
                    "type": "boolean",
                    "description": "execute_sequence 是否先从当前末端平滑过渡到序列首点（默认 true）",
                },
                "mode": {
                    "type": "string",
                    "enum": ["auto", "linear", "joint"],
                    "description": (
                        "move_to 规划模式：auto（默认，大跨度 >0.45m 优先自然快速的 MoveJ，中短距离优先精确直线 MoveL，遇奇异或自碰自动互为回退）；"
                        "linear（严格笛卡尔直线）；joint（关节空间直达）"
                    ),
                },
                "elbow_pose": {
                    "type": "array",
                    "items": {"type": "number"},
                    "description": "可选肘部目标 3D 位置 [x,y,z]（米，冗余臂零空间生效：不损末端精度，引导肘部抬平/外展，如敬礼）",
                },
                "center": {
                    "type": "array",
                    "items": {"type": "number"},
                    "description": "move_arc 圆心 [x,y,z]（米，与 radius 配合画圆/圆弧）",
                },
                "radius": {
                    "type": "number",
                    "description": "move_arc 半径（米，如 0.12）",
                },
                "plane": {
                    "type": "string",
                    "enum": ["yz", "xy", "xz"],
                    "description": "move_arc 所在平面：yz（默认，身前竖直画布）、xy（水平桌面）、xz（侧面竖直面）",
                },
                "angle_deg": {
                    "type": "number",
                    "description": "move_arc 圆心角（度，默认 360 整圆，正逆时针/负顺时针，支持 180 半圆、720 两圈）",
                },
                "start_angle_deg": {
                    "type": "number",
                    "description": "move_arc 起始相位角（度，默认 0）",
                },
                "via": {
                    "type": "array",
                    "items": {"type": "number"},
                    "description": "move_arc 三点定弧途经点 [x,y,z]（米，与 target 配合）",
                },
                "target": {
                    "type": "array",
                    "items": {"type": "number"},
                    "description": "move_arc 三点定弧终点 [x,y,z]（米）",
                },
                "arms": {
                    "type": "object",
                    "description": (
                        "多臂同步目标字典（与 arm 二选一，传 arms 时忽略 arm 及单臂目标字段；一次调用同拍起跑并做双臂互碰联合预检）："
                        "move_to 传 {\"arm_l\": [x,y,z], \"arm_r\": {\"pose\":[...],\"elbow_pose\":[...]}}；"
                        "execute_sequence 支持混合传参（某臂传圆弧字典 {\"center\":[...],\"radius\":0.1,\"plane\":\"yz\"}、另臂传折线顶点列表 [[...],...]）；"
                        "move_arc 传 {\"arm_l\": {\"center\":[...],\"radius\":0.1}, ...}；"
                        "move_joints 传 {\"arm_l\": {\"targets_deg\": ...}, \"arm_r\": {\"targets_deg\": ...}}"
                    ),
                },
                "speed_scale": {
                    "type": "number",
                    "description": "可选速度倍率 [0.1, 1.0]（默认 1.0；仅允许减速不超限速，如 0.4 为慢速轻柔移动）",
                },
                "targets_deg": {
                    "type": ["object", "array"],
                    "description": "move_joints 绝对目标关节角（度）：传关节名字典（未列关节保持当前角）或完整自由度数组",
                },
                "deltas_deg": {
                    "type": ["object", "array"],
                    "description": "move_joints 相对关节角增量（度）：传关节名字典（如仅微调单关节）或完整自由度数组",
                },
                "targets": {
                    "type": ["object", "array"],
                    "description": "move_joints 绝对目标关节角（弧度，支持字典或完整自由度数组）",
                },
                "deltas": {
                    "type": ["object", "array"],
                    "description": "move_joints 相对关节角增量（弧度，支持字典或完整自由度数组）",
                },
                "sync_duration": {
                    "type": "boolean",
                    "description": "传 arms 多臂同步时是否自动对齐时长、同起同落（默认 true；false 则各臂独立最快完成）",
                },
                "repeat": {
                    "type": "integer",
                    "description": (
                        "execute_sequence 连续重复次数：默认 1；1~20 表示连续执行指定次数后自动结束；"
                        "-1 表示无限循环（直到调用 stop_motion 或下发新动作覆盖）。"
                        "需要重复多次或持续循环直到喊停时一次传入，内部无缝衔接零停顿，切勿多轮反复重调"
                    ),
                },
                "ping_pong": {
                    "type": "boolean",
                    "description": (
                        "execute_sequence 往返开关（默认 false）：true 时沿路径原路往返"
                        "（如 [A, B, C] 生成 A→B→C→B→A，适合挥手、摆动、来回画线）；"
                        "false 时单向循环（repeat!=1 时自动闭合回起点，适合画圆/画方/画V）"
                    ),
                },
                "input_topic": {"type": "string"},
                "input_topics": {
                    "type": "array",
                    "items": {"type": "string"},
                },
                "control_interface": {"type": "object"},
                "urdf_xml": {"type": "string"},
            },
            "required": ["action"],
            "x-action-params": {
                "get_pose": {
                    "params": ["arm", "joints", "at_stamp_ms", "extra_joints"],
                    "description": "查询当前可用机械臂名、末端位姿、joints_deg、joint_axes、joint_limits_deg、recommended_poses_m、rest_joints_deg 及全身 3D 地标 body_landmarks_m（只读查询，不动真机；可选传 joints 离线正解或 at_stamp_ms 曝光时刻插值）",
                },
                "move_to": {
                    "params": ["pose", "arm", "arms", "mode", "elbow_pose", "speed_scale", "sync_duration", "seed", "extra_joints"],
                    "description": "点到点平滑到位（预检失败不动真机，求解器自动避让躯干/头部）：大范围伸展可直接参考 get_pose 的 recommended_poses_m；需引导肘部姿态时可附加 elbow_pose；多臂同时到位可用 arms（默认同起同落）",
                },
                "move_by": {
                    "params": ["arm", "dx", "dy", "dz", "droll", "dpitch", "dyaw", "keep_orientation", "speed_scale", "extra_joints"],
                    "description": "相对当前末端进行平移或旋转微调（+X前/+Y左/+Z上，单位米/弧度）",
                },
                "move_arc": {
                    "params": ["arm", "center", "radius", "plane", "angle_deg", "start_angle_deg", "via", "target", "arms", "speed_scale", "sync_duration", "extra_joints"],
                    "description": "沿圆或空间三点弧平滑运动（内部自动 2cm 采样与 S 曲线平滑）：画圆传 center+radius（默认 plane=yz 身前竖直面）；绕障弧传 via+target；多臂同时画弧传 arms",
                },
                "move_joints": {
                    "params": ["arm", "targets_deg", "deltas_deg", "targets", "deltas", "arms", "speed_scale", "sync_duration", "extra_joints"],
                    "description": "按关节角直接控制（支持度 targets_deg/deltas_deg 与弧度 targets/deltas，自动做限位与自碰撞预检）：可用于单关节精确微调（参考 joints_deg/joint_axes/joint_limits_deg）或同步复位到 rest_joints_deg",
                },
                "execute_sequence": {
                    "params": ["poses", "arm", "arms", "repeat", "ping_pong", "connect_from_current", "speed_scale", "sync_duration", "seed", "extra_joints"],
                    "description": (
                        "连续轨迹执行（预检失败不动真机，自动 2cm 直线插值与拐角平滑）：画折线/图形只需传关键顶点；"
                        "重复多遍传 repeat=2~20，持续循环直到喊停传 repeat=-1（不阻塞对话，用户喊停时调 stop_motion 即可）；"
                        "往返挥手/来回摆动加 ping_pong=true；多臂异构同步通过 arms 分别传圆弧字典或顶点列表"
                    ),
                },
                "stop_motion": {
                    "params": ["arm"],
                    "description": (
                        "平滑停止机械臂当前运动或无限循环并保持当前姿态（不传 arm 停止全部臂）。"
                        "不会触发全机急停或关闭底层使能，停完可直接下发下一个动作；用户喊停、结束循环时优先调用本动作"
                    ),
                },
            },
            "x-completion": {
                "actions": ["move_to", "move_by", "move_arc", "move_joints", "execute_sequence"],
                "timeout": acp_timeout_s,
            },
            "x-hooks": {
                "on_interrupt_all": {"action": "interrupt"},
                "on_interrupt_motion": {"action": "interrupt"},
            },
            "x-is-dangerous": True,
            "x-resource": resources,
        },
        "configSchema": {
            "type": "object",
            "properties": {
                "arm_group": {"type": "string", "default": "", "scope": "instance"},
                "workspace_z_min_m": {"type": ["number", "null"], "default": None, "scope": "instance"},
                "tip_link": {"type": "string", "default": "", "scope": "shared"},
                "urdf_path": {"type": "string", "default": "", "scope": "shared"},
            },
            "required": [],
        },
        "topic_out": [
            {
                "topic": topic,
                "format": "control/joint",
                "desc": "motus.control/1 关节位置指令流",
            },
            {
                "topic": pose_topic,
                "format": "data/json",
                "desc": "当前末端位姿与可达范围摘要（FK）",
            },
        ],
        "topic_in": [
            {"format": "sensor/skeleton", "desc": "全身实时关节状态（连接驱动 joints 卡片，自动按关节名对齐）"},
            {"format": "control/eef", "desc": "在线末端位姿流（可选，默认驱动默认臂；多臂机型可通过 arm_group 绑定单臂）"},
        ],
    }]
