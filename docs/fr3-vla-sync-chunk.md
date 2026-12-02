# FR3 VLA 同步块：接线、配置与离线验收

本文给出 FR3 Servo、ActuCore `vla` 和 Cloud π₀.₅ 的接口对账与画布配置参考。**Driver 和 Cloud 已有版本化实现，核心字段静态对齐；当前画布仍不能直接启动生产闭环。** 本文不提供 DDS 或真机运行指令。

## 一块动作怎样结束

两个 RGB 相机和一条 `state/joint` 实测状态流进入 VLA；VLA 用 `motus.vla/1` 向 Cloud 推理，只把协商允许的步数沿一条 `control/joint` 边发给 Servo。Cloud 返回动作，不判断硬件是否完成。Servo 必须依据独立测量确认手臂和夹爪的执行结果与静止状态。最后一步发出、驱动接纳、看门狗触发都不算完成。

VLA 等待与当前 `(source, session_id, generation, chunk_id)` 匹配且未逾期的 `completed`、`stationary: true` 回执；下一块只使用完成后重新采集并接收的影像、模型状态与权威反馈。推理超时、返回时状态漂移超限或块格式错误不发布该块。发布首步前，两路最新的 `state/joint` 与 ready 必须都新鲜、当前实测值逐轴相等，再比较相对冻结观测的漂移；异步到达导致不等时丢弃当前未发布块，不降级为容差匹配。若无旧块锁闭，收到新鲜、同源且一致的样本后可重新推理，不复用已拒绝的动作。回执缺失或失效不会推进，也不会退回连续执行。详见 [通用同步块契约](vla-sync-chunk.md)。

## 三仓契约对账

按下列顺序定义全部 8 个槽位。Driver 使用 `joint_names`，Cloud 的 `state_names` 和 `action_names` 必须逐项同序；仅有 8 维不代表兼容。

```json
["fr3_joint1", "fr3_joint2", "fr3_joint3", "fr3_joint4", "fr3_joint5", "fr3_joint6", "fr3_joint7", "fr3_gripper"]
```

| 对账项 | FR3 目标 | 已核对的版本与差异 |
|---|---|---|
| 动作空间 | 两端均为 `joint_position`；8 维有序名称如上。`arm` 段 offset 0、count 7，`gripper` 段 offset 7、count 1；两段都执行。夹爪 0 = 全开 80 mm，1 = 全闭／抓取；Driver 用闭合度驱动开／抓两态（从打开到抓取阈值 0.35，从抓取到释放阈值 0.15），反馈仍是实测开度换算的连续闭合度，不用命令或抓取标志代替。 | Driver `franka/fr3/servo.py::build_descriptor` 的两段 `resource` 分别为 `arm`、`gripper`，`unit` 分别为 `rad`、`normalized`。Cloud `runtimes/fr3_pi05/policy.py::capabilities` 的 `control_groups` 含段名、范围和 mode，不重复声明资源和单位；`native_mode=fr3_joint7_rad_gripper_closure1`。Cloud 输入将第 8 维闭合度转为 checkpoint 的 `1 - closure` 开度，输出第 8 维保留闭合度并裁剪至 `[0,1]`。 |
| 模型能力 | `action_dim=8`、`state_dim=8`、`control_hz=14`、`chunk_size=50`、`supports_rtc=false`、`needs_state=true`、`needs_eef_state=false`、`n_cameras=2`、`image_size=224`。 | Cloud `fr3_pi05` 实现声明这些字段，并检查有限的 50×8 动作和手臂关节限位。它使用本地 LeRobot checkpoint 与配套配置和处理器，不使用旧 `pi05_droid` manifest；这不证明实际权重已就绪。 |
| 影像 | 两路 `sensor_msgs/msg/CompressedImage`（画布 `image/jpeg`）；`camera_map` 按 topic 绑定 `top_rgb` 和 `wrist_rgb`。 | Cloud 明确要求这两个键，分别映射到 `observation.images.base_0_rgb` 和 `observation.images.right_wrist_0_rgb`。Driver `franka/fr3/camera.py` 的不同 RGB 实例仍声明相同 `camera_info.id=intel/realsense/rgb`；ActuCore 要求唯一且与上游声明精确匹配。 |
| 同步预算与反馈 | 两端各声明 `max_infer_wait_ms=5000`、`max_state_drift=[0.03, 0.03, 0.03, 0.03, 0.03, 0.03, 0.03, 0.05]`、`max_exec_steps=20`、`chunk_deadline_ms=15000`；仅 VLA 实例选择 `exec_steps=10`；Driver `rate.watchdog_ms=500`。 | Driver `servo.py` 已接上同步 sink 和测量反馈；`_publish_feedback` 以同一次手臂和夹爪采样为 `state/joint` 与 ready 填同一组值、同一时间戳。Servo 声明 `expected_hz=max_hz=14`。 |

本次对账锁定 Driver `cfeb72f3732d5ff91690559e6d0b5acb60aefd93` 与 Cloud `8d0343ebb96b862b4940b5b04e08b4d88353431f`。旧 DROID 并非可替换的 FR3 模型：虽然也是 8 维，但部署示例是 `joint_velocity`、30 Hz、15 步。

## 画布与 VLA 实例配置

### 当前阻断

1. **相机身份冲突。** 两张 `ext_camera` 卡的 RGB topic 各自为 `/<namespace>/ext_camera/<实例 ID 的连字符转下划线>/rgb`，但不同 topic 和 `frame_id` 不等于不同 `camera_info.id`。Driver 需为两路提供稳定、不同的 ID；不要在本地 map 里覆盖已声明的 ID。
2. **Servo 反馈发现与启动顺序未对接。** 当前 `servo` 实例既是控制下游，又是唯一 8 维 `state/joint` 来源；旧 `joint_states` 只是 7 轴骨架流。接回同一 Servo 会形成 Core 启动依赖环。Servo 的 `info` 在空闲时可读，但 state、ready、receipt 发布端只在获授权的 Servo 启动后创建。Core 先处理无环节点，再按保存的卡片顺序尝试环内节点；VLA 先启动时即使已有静态话题名，也可能因反馈发布端未出现而失败。Servo 在前只是可能满足依赖的顺序，还要求 Core 能解析真实命令 topic、按实例回放确认、在 VLA 绑定前完成反馈发现；不能把排序或静态 `info` 当冷启动验收。仍需核实修正相机 ID 后的完整冷启动与反馈发现契约，不应自动提前取得设备或绕过授权。

**Servo 实例授权。** 本版 Driver 的 `confirm_motion` 是实例级布尔配置，默认 `false`。Core 的画布 HTTP MCP 路径在 `start` 前回放同一卡片保存的实例配置；Driver 将明确确认绑定到配置所解析的控制器。工具级共享确认、字符串 `"true"` 或未确认实例都不等价。保存的 `true` 可能在后续启动被回放并重新绑定届时解析的控制器；变更设备选择或映射不能沿用旧授权。保存 `false` 撤销后续启动授权，不停止当前运行，也不替代物理急停。

### 接口与布局示例

下面是**当前接口的静态示例，不是可运行布局**。`servo` 挂在 Franka FR3 Driver（`franka-fr3-driver`）上，控制输入与状态输出均为端口 `"0"`；控制订阅 topic 取已解析的上游 `input_topic`。实例 `fr3-servo` 的状态为 `/<namespace>/fr3_servo/state/joint`，描述符中的反馈为同前缀下的 `sync/ready` 和 `sync/receipt`。转成可运行布局前必须解决上面两项阻断。所有 `<…>` 取实际声明；Agent Core 对外挂载路径为 `/api`。

**布局正文**：先通过 `POST /api/canvas/claim-edit` 取得 `{"session_id":"<editor session>"}` 对应的编辑权，再按 `POST /api/canvas/layout` 结构保存；这是完整布局，不是增量补丁。可用 `GET /api/canvas/layout` 回读。

```json
{
  "cards": [
    {"id":"fr3-top", "mcpId":"<top camera MCP ID>", "toolName":"ext_camera"},
    {"id":"fr3-wrist", "mcpId":"<wrist camera MCP ID>", "toolName":"ext_camera"},
    {"id":"fr3-vla", "mcpId":"<ActuCore MCP ID>", "toolName":"vla"},
    {"id":"fr3-servo", "mcpId":"<FR3 Driver MCP ID>", "toolName":"servo"}
  ],
  "connections": [
    {"id":"top-vla", "fromCardId":"fr3-top", "toCardId":"fr3-vla", "fromPortIdx":"0", "toPortIdx":"0", "format":"image/jpeg", "fromTopic":"<top DDS topic>"},
    {"id":"wrist-vla", "fromCardId":"fr3-wrist", "toCardId":"fr3-vla", "fromPortIdx":"0", "toPortIdx":"0", "format":"image/jpeg", "fromTopic":"<wrist DDS topic>"},
    {"id":"state-vla", "fromCardId":"fr3-servo", "toCardId":"fr3-vla", "fromPortIdx":"0", "toPortIdx":"1", "format":"state/joint", "fromTopic":"/<namespace>/fr3_servo/state/joint"},
    {"id":"vla-servo", "fromCardId":"fr3-vla", "toCardId":"fr3-servo", "fromPortIdx":"0", "toPortIdx":"0", "format":"control/joint", "fromTopic":"<VLA control DDS topic>"}
  ],
  "execConnections": [],
  "transform": {},
  "session_id": "<editor session>"
}
```

同一个 VLA JPEG 端口 `"0"` 接两路不同 topic；模型视角由 `cam_key` 决定，不用连线先后推断。控制边必须是 VLA 唯一的控制输出，也是该 Servo 的唯一控制输入；其 `fromTopic` 等于 VLA 实例的 `topic`，且与 Servo 接收 topic 一致。

**共享配置**：`PUT /api/canvas/tool-config/{mcpId}/vla`，`{mcpId}` 是 ActuCore MCP ID，正文直接是配置对象，不包 `config` 或 `data`。`cloud_model_name` 取实际 `/capabilities.model`：显式 `MODEL_NAME` 优先，否则为 `fr3-pi05@<checkpoint tag>`（`pretrained_model` 用父目录名）。`fr3-pi05` 只是可配置示例名，不是生产登记事实。示例 `timeout_ms` 是 provider HTTP 配置，不是块期限；同步推理预算以双方协商后的 `max_infer_wait_ms` 为准。实际私有 endpoint 和凭据不得写入共享模板；生产端点需校验证书与主机身份。

```json
{
  "provider": "vla_cloud",
  "endpoint": "<FR3 motus.vla/1 HTTPS endpoint>",
  "cloud_model_name": "<model from verified FR3 capabilities>",
  "timeout_ms": 5000,
  "action_space": "joint_position"
}
```

**实例配置**：`PUT /api/canvas/tool-config/{mcpId}/vla/fr3-vla`，正文也是配置对象。相机 ID 从两张 `ext_camera` 卡分别回读：必须精确等于各自上游的 `camera_info.id`，且互不相同。`role` 也须非空且两路唯一（例如 `top` 和 `wrist`）。不要以改写本地 `camera_id` 绕过当前 Driver 的重复声明。

```json
{
  "execution_mode": "sync_chunk",
  "rate_hz": 14,
  "topic": "<VLA control DDS topic>",
  "camera_map": {
    "<top DDS topic>": {"camera_id":"<distinct top upstream ID>", "role":"<top role>", "cam_key":"top_rgb"},
    "<wrist DDS topic>": {"camera_id":"<distinct wrist upstream ID>", "role":"<wrist role>", "cam_key":"wrist_rgb"}
  },
  "sync_chunk": {
    "max_infer_wait_ms": 5000,
    "max_state_drift": [0.03, 0.03, 0.03, 0.03, 0.03, 0.03, 0.03, 0.05],
    "max_exec_steps": 20,
    "exec_steps": 10,
    "chunk_deadline_ms": 15000
  }
}
```

**回读与注入**：`GET /api/canvas/tool-configs` 的 `data` 下应分别有 `<mcpId>:vla` 和 `<mcpId>:vla:fr3-vla`。数据库能回读不代表启动时已注入。Core 从 Servo 的 `info.control_interface` 取 `motus.control/1` 描述符；`rate.watchdog_ms` 和 `sync_chunk` 中的 `schema: motus.sync_chunk/1`、两条不同的绝对 `ready_topic`／`receipt_topic` 及 Driver 侧预算随描述符注入。不要把描述符、反馈话题或看门狗手填进 VLA 配置，也不要为这两条反馈话题画边；上面的 `state/joint` 仍必须显式接入。VLA 绑定前，Driver 的两条反馈发布端须可被发现（例如由常驻测量桥预先声明，与动作使能无关）；只读到 `info` 中的话题名不算具备反馈。

## 本地验收与证据边界

Cloud 能力字段通过锁定提交的源码静态探针核对；未加载生产 checkpoint，也未执行真实留出数据与 GPU 的原生／HTTP 对齐。在主项目的任务工作树根目录可运行离线链路测试：

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=actucore:perception/utils python3 -m pytest -p no:cacheprovider -q actucore/tests/test_fr3_vla_sync_chain.py
```

该入口使用真实 VLA 卡和本机回环 HTTP 客户端链路，以模拟 DDS、Driver、Cloud 模型和合成测量验证软件闭环。该测试检查两路命名图像和实测语义的 8 维状态进入推理、只回放前 10 步且等待有效回执，并覆盖错误契约、缺夹爪维和推理超时等拒绝场景。另有 [Core 画布回环测试](../agent-core/tests/test_fr3_vla_canvas_bridge.py) 覆盖：唯一控制边可启动，额外控制目标和第二控制源分别被拒绝。离线结果不验证生产 Driver 的双资源完成测量、真实 DDS 消息传输或负载、生产 Cloud 模型及权重，或 FR3 真机动作。

主项目核对基线为 `d837d350a2212208ab81b7072299b22c37e6ec0b`。源码入口：[画布存储](../agent-core/src/api/canvas.py)、[项目启动与拓扑注入](../agent-core/src/api/config.py)、[VLA 绑定与执行](../actucore/plugins/vla/plugin.py)、[同步协商](../actucore/plugins/vla/negotiate.py)、[相机绑定](../actucore/plugins/camera_bindings.py)、[Cloud provider](../actucore/plugins/vla/providers/vla_cloud.py)。
