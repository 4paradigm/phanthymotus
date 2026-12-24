# 机械臂 3D 视觉抵近与对准（`armnavi`）

> 状态：已完成核心实现、离线闭环仿真（1024+ 单测与天轶 2.0 真实 CAD URDF 仿真）以及 **Tianyi 2.0 真机 (`10.100.129.72`, 2026-12-25) 全链路实测验证**（镜像 `actucore:release.261224.5878a52-jetson-jp6.1` commit `9357517` + `tianyi2.0:release.261224.aa6eaed` commit `a285f6b`）：
> - **桌面方瓶完整 `pick → place`（`17:13:08–17:14:24`，录屏 `抓取成功.mp4`）**：贴腹盲区木桌下冠状面侧展 `pre_lift` 零碰桌沿 → 3D 前壁净空 + 外边缘自适应让位 `approach`（停在瓶前 ~4–5 cm，零碰瓶）→ `prepare_grasp` → `align_and_insert` → `grasp` 稳握东方树叶方瓶 → `retreat(up)` 垂直提起（ACP 完成：`9.8 mm / 1.1°`）→ `armnavi.place(relation="table", offset_xyz=[0, 0.1, 0])` 悬停左移 10 cm → 垂直缓降 → 自动 `release` 直立稳放桌面 → 轴向撤离（ACP 完成：`11.3 mm / 1.1°`）。
> - **无桌空中递物 `approach`（`17:17:53–17:18:46`，录屏 `抵近成功.mp4`）**：自动跳过 `pre_lift`，自然平滑抵近至手持瓶前 ~5 cm 安全净空处（ACP 完成：`7.9 mm / 0.3°`），零碰瓶、零碰人手。

本文档描述 ActuCore 中通用的机械臂视觉伺服卡片 `armnavi`、末端执行器声明契约 `motus.eef_profile/1`，以及它与通用逆解卡片 `ik`（PR #544）、机械臂 `servo` 卡片和独立手/夹爪驱动之间的分工边界。

## 一、核心分层与画布连线

```text
camera (motus.camera/1: 内参 K/FOV + 手眼外参 extrinsics / vendor.mounts / body_mount)
  ├─→ vop (data/json 检测+bbox) ─────────┐
  └─→ depth (image/depth-zlib) ──────────┼─→ actucore: armnavi (通用 3D 抵近/对准/回退)
                                         │        │ output 0: control/eef (motus.control/1 eef_pose)
actucore: ik (PR #544) ──(eef_pose)──────┘        ↓
   ↑  (sensor/skeleton ← driver: joints)   actucore: ik (CLIK + 自碰撞 + 末端工具包络)
   └─(control/joint)─→ driver: arm_servo / servo

driver: eef_grasp (独立末端抓取卡，屏蔽灵巧手 / 二指夹爪 / 吸盘差异)
  ├─ 在 info() 声明 eef_profile (`motus.eef_profile/1`)，由 agent-core 自动透传给 armnavi 与 ik
  └─ 负责具体末端型号专属动作：prepare_grasp / grasp / hold / release
```

这条切分避免了两类工程死胡同：

1. **避免 M 条臂 × N 种手的组合爆炸**：`armnavi` 不解 IK、不碰任何机械臂 SDK，也不硬编码特定手型号的抓取逻辑；它统一输出 `motus.control/1` 的 `eef_pose` 到 `ik`（再复用所有现有臂驱动的 `servo` 卡片）或 `servo_eef`。
2. **避免 `motion_gate` 控制权抢占**：从抵近位到抓取位的微调对准与沿轴推进（`align_and_insert`）仍然走同一条 `control/eef` 数据面流，不需要中途停掉 `servo` 去和驱动内其他卡片抢互斥锁；手驱动只负责手本体动作，若有专属对准算法，只需算出 TCP 局部偏移 `offset_tcp` / `rot_tcp` 传入 `align_and_insert`。

## 二、不同手/夹爪抵近位置不同，如何做到卡片通用？

**不统一机械臂法兰（`tip_link`）的位置，而是统一「功能握持中心（TCP）的语义坐标系」：**

- **原点 `O_tcp`**：手/夹爪真正吃住物体的中心（二指爪指尖闭合中心 / 灵巧手掌心虎口中心 / 吸盘端面中心）；
- **`+Z_tcp`（接近轴）**：指向物体、沿其推进接触的方向；
- **`+X_tcp`（开合轴）**：两指开合或拇指对掌方向；
- **`+Y_tcp`**：右手系补轴（侧抓时保持朝上，防止灵巧手翻转）。

每种手/夹爪在自身驱动的 `info()` 中声明一份极小的静态 **`motus.eef_profile/1`**：

```json
{
  "schema": "motus.eef_profile/1",
  "name": "linkerhand_l20",
  "tcp_offset": [0.03, 0.0, 0.14, 0.0, 0.70710678, 0.0, 0.70710678],
  "approach_mode": "side",
  "standoff_m": 0.12,
  "insert_depth_m": 0.09,
  "retreat_m": 0.14,
  "envelope_radius_m": 0.10,
  "finger_length_m": 0.08
}
```

- `agent-core` 启动项目时自动把画布上手驱动声明的 `eef_profile` 同时下发给参与 `control/eef` 连线的 `armnavi` 和 `ik`（前者用于 TCP 抵近换算，后者用于将外挂手部纳入自碰撞胶囊体检测）。手/夹爪驱动须保证在 `start()` 之前调用 `info()` 即可返回静态 `eef_profile`（`agent-core` 在发现阶段按 `control/grasp`/`state/grasp` 端口或 `x-declares-eef-profile: true` 惰性探测 `info()`，不改变画布启动拓扑顺序）。
- `armnavi` 对所有手执行同一条抵近公式：
  $$p_{\text{tcp,approach}} = p_{\text{obj}} - d_{\text{standoff}} \cdot \hat{a}, \qquad T_{\text{base}\to\text{flange}} = T_{\text{base}\to\text{tcp}} \cdot \left(T_{\text{flange}\to\text{tcp}}\right)^{-1}$$
- 换手时无需改 `armnavi` 代码：二指夹爪自动从上方抵近并补偿 15 cm 轴向偏移，灵巧手自动从侧方抵近并补偿掌心偏移与 90° 朝向，且抵近完成时都会返回统一结构的 `handoff` 载荷（目标基坐标、估算尺寸、当前 TCP/法兰位姿、接近轴方向、建议推进深度）。

## 三、相机手眼外参契约（Fail-Closed）

3D 机械臂不允许像底盘 2D 导航那样猜保守视场角——外参方向错一个符号就会撞桌。`armnavi` 按以下优先级读取外参，全部缺失时**连接下游控制卡直接拒绝启动**：

1. **`motus.camera/1` 中的 `extrinsics` 字段**（`perception/plugins/camera_info.py` 会在 `vop` / `visual_depth` 处理链中透传）：
   ```json
   {
     "schema": "motus.camera_extrinsics/1",
     "mount": "eye_to_hand",
     "parent_frame": "base_link",
     "translation": [0.40, 0.0, 0.90],
     "quaternion": [0.0, 1.0, 0.0, 0.0],
     "source": "measured"
   }
   ```
   - `eye_to_hand`：`parent_frame` 必须与下游控制卡 `descriptor.frame`（如 `base_link`）严格一致；
   - `eye_in_hand`：每拍按 `T_base_flange(live FK) @ T_flange_cam` 实时反投影目标到基坐标系。
2. **`vendor.body_mount`（`motus.camera_mount/1` 实时/静态话题）**：兼容 Kuavo/G1 等头部带运动学外参发布的相机驱动。
3. **卡片配置 `camera_extrinsics` 兜底**：允许在调试阶段手动填写，但会在 `info().degraded` 中明示。

## 四、标准抓取编排（一键 `pick` 与五步原语）

- **一键抓取与视觉放置（推荐）**：将 `armnavi` 的 `control/grasp` 与 `eef_grasp` 的 `state/grasp` 互连（`motus.grasp/1`）：
  - `armnavi.pick(target="bottle")`：自动完成 `approach → prepare_grasp → align_and_insert → grasp → retreat(up)` 全流程，并在抓牢瞬间自动记录通用持物载荷 `HeldPayload`（物体中心相对 TCP 局部向量 `obj_in_tcp`、物体底面相对 TCP 悬垂高度 `bottom_offset_z = grasp_tcp_z - table_z`、水平包络尺寸与主轴）；
  - `armnavi.place(target="plate", relation="on")`（支持 `on` / `into` / `left_of` / `right_of` / `front_of` / `table` + `offset_xyz`）：先多帧锁定目标 3D 位置与顶面高度 → 按持物载荷包络高空避障平移至落点正上方 → 保持持物竖直姿态垂直缓降 → 经 `control/grasp` 自动 `release` → 沿 `-Z_tcp` 轴向安全撤离（侧抓灵巧手水平后退、俯抓夹爪/吸盘竖直上抬），无需大模型手算坐标或混调 `ik.move_by`。
- **分步原语（手动调试或无 `control/grasp` 连线时）**：
  1. `armnavi.approach(target="cup#white")`：3D 多帧确认目标 → 结合深度自动桌面检测与障碍物绕行先抬升至安全过渡高度 → 视觉伺服抵近到 `standoff_m` 预抓取位 → ACP 回调返回 `handoff`。
  2. `eef_grasp.prepare_grasp(handoff=...)`：末端执行器驱动张开或摆好预抓手型，并按具体手/夹爪几何返回 `align_and_insert` 推进与偏移参数。
  3. `armnavi.align_and_insert(insert_depth_m=..., offset_tcp=...)`：应用末端驱动计算的 `offset_tcp`/`rot_tcp`，低速沿 `+Z_tcp` 推进进入抓取区。
  4. `eef_grasp.grasp(handoff=...)` / `eef_grasp.hold(...)`：由具体末端驱动执行触觉停、电流停、位置反馈停或力控夹紧保持。
  5. `armnavi.retreat(direction="up", distance_m=...)`：保持抓握姿态安全垂直抬升或沿轴后撤，到位后调用 `eef_grasp.release()` 释放。

## 五、安全阈值来源说明与真机验证前检查清单

- **实测依据与推导阈值**：
  - `ik` 在线流 `ttl_ms` 下限默认 `min_ttl_ms = 150 ms`（并严格受下游 `min(max_command_ttl_ms, watchdog_ms)` 上限夹紧；Tianyi 2.0 `arm_servo` 声明 `watchdog_ms = 200 ms`，实际生效下限 150 ms、上限 200 ms）：基于 Tianyi 2.0 Jetson (`10.100.129.72`) 实测，30 Hz 下默认 `66 ms` TTL 在跨域 socket-bridge 抖动下丢弃 `260/1212`（`21.5%`）帧并触发 5 次误看门狗保持，放宽至 `150 ms` 后零误丢帧（2026-12-25 最新镜像复测全链路 0 拒收）。
  - `armnavi` 的 `max_obs_age_ms = 1500` 为**基于实测频率推导的估计值**（Tianyi 2.0 实测 VOP ~4.3 Hz / 平均 ~230 ms 且偶发 ~800 ms 推理抖动，depth ~8 Hz、`torso_mount` ~11.5 Hz、joints ~27 Hz），留出约 2~3 帧漏检余量；默认 `0.08 m/s` 下 1.5 s 对应 12 cm 潜在目标位移，末端位姿反馈新鲜度单独由 `max_eef_age_ms`（默认 `500 ms`，自动按 `ik`/驱动 `rate.max_obs_age_ms` 收紧至如 `300 ms`）约束。
  - `ik` 在 `info()["control_interface"]` 中自动基于 URDF 采样并声明 `workspace`（`shoulder_origin_m`、`max_reach_m`）及多臂 `arms[*].workspace`，`armnavi` 由此启用双臂 `arm="auto"` 就近选臂与球面可达门禁。
  - `MODE_ALIGN_INSERT` 重力下垂宽容：正常到位判据为 `pos_tolerance_m=0.015` / `rot_tolerance_rad=0.08`；仅当近距插入连续 `1.2 s` 停滞在 `<= 22 mm / 0.12 rad`（人形臂重力下垂静差，Tianyi 2.0 实测 15.3 mm）时自动判稳完成并继续抓取，避免空等 5 s 超时跳过 `grasp`。
- **工程保守估算（`estimated`，待真机实测标定）**：`max_linear_speed_m_s=0.08`、`insert_speed_m_s=0.06`、`retreat_speed_m_s=0.08`、`pos_tolerance_m=0.015`、`rot_tolerance_rad=0.08`、`settle_s=0.20`、`min_table_z_m=null`（默认自动：地面系兜底 `0.02 m`；上身/非地面系优先使用深度自动桌面检测，无桌面场景如空中递物/货架默认 `require_table_surface=false` 时回退至地面/工作空间下界与走廊 3D 深度障碍物保护并在 `info()["degraded"]` 显式提示，而 `place(relation="table"|"left_of"|"right_of"|"front_of")` 仍严格要求有效桌面高度；纯桌面作业可设 `require_table_surface=true` 强制无桌面 fail-closed）、`table_margin_m=0.02`、`obstacle_margin_m=0.03`、`stuck_timeout_s=5.0`、`stuck_min_progress_m=0.005`（速度类上限均会被下游驱动 `descriptor.limits.max_velocity` 进一步夹紧）。
- 先在下游 `arm_servo` 卡片开启 `dry_run: true`，核对 `armnavi` 调试画面 `/actucore/armnavi/view` 中投影的 `OBJ`、`TCP_GOAL`、青色桌面沿与橙色障碍物圆是否与实际对齐。
- 若相机动态外参声明 `accuracy_validated: false`，`armnavi.info()["degraded"]` 会给出显式告警，务必先低速验证。
- 默认已采用保守首次联调线速度 `max_linear_speed_m_s = 0.08 m/s`；首次真机测试时可将 `insert_speed_m_s` 进一步降至 `0.03 m/s`，并确保急停/打断钩子（`stop_motion` + `ik.interrupt`）可用；验证稳定后再按需上调速度。
