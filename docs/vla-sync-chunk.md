# VLA 同步块执行契约

`sync_chunk` 适合网络推理较慢、但下游能独立测量执行结果的链路。它在**真实完成并静止**后才采集下一组观测。默认仍是 `continuous`：不需要完成通道，沿用原单步 TTL、观测年龄、频率和看门狗。卡片配置和 Driver 必须同时声明 `sync_chunk`，协商失败不能退化为连续执行。

本阶段只验证软件闭环。已在役的物理设备没有因本改动获得 `sync_chunk` 能力；只有能提供真实完成与静止反馈的适配器才可发布该描述符。端点健康、动作接收、发布最后一步、Driver `apply` 返回和看门狗触发都不是完成凭证。

## 协商和输入

卡片通过配置选择 `execution_mode: sync_chunk`，并在 `sync_chunk` 对象提供：

| 字段 | 含义 |
|---|---|
| `max_infer_wait_ms` | 首步允许的最老观测年龄，也是单次同步推理等待的上界。 |
| `max_state_drift` | 按 Driver `joint_names` 排列的逐轴绝对漂移阈值，单位与描述符一致。 |
| `max_exec_steps` | 块内步数上限，不能超过模型声明的 `chunk_size`。 |
| `chunk_deadline_ms` | 从开始回放到验证执行终态的执行预算，与推理等待独立。 |
| `exec_steps` | 可选；本卡希望执行的步数，须落在协商上限内。 |

Driver 的 `control_interface.sync_chunk` 为同一组上限，并显式声明 `schema: motus.sync_chunk/1`、绝对 `ready_topic`、绝对 `receipt_topic`。上限取双方较严的值，动作、状态和 Driver 关节轴须明确对齐。本版只接纳纯 `joint_position`。同步块要求一对一的控制拓扑：VLA 恰好一条控制输出，下游也只能有这一条控制输入。额外控制目标（含离线或未声明的下游）或第二个控制源都会使 Core 不传同步扩展；卡片拒绝以同步模式启动，不会自动降为连续模式。这项限制不改变 `continuous` 的常规拓扑与仲裁。

多相机按 `cam_key` 采样，不按画布连线或帧到达顺序。给每路观测绑定唯一 `cam_key`、`camera_id` 和 `role`；需要显式指定时，用 `camera_map` 以实际图像话题为键设置这三个字段。同步模式接多路相机时，provider 的 capabilities 必须显式声明 `camera_keys`，且与绑定的 `cam_key` 集合完全一致；缺失、重复或不匹配时拒绝启动。单路既有接法仍可使用旧默认名称。

`ready_topic` 传 `motus.sync_chunk/1` `kind: state`，带真实关节 `values`、Unix `stamp_ms`、`ready`、`stationary`、`holder`（当前控制来源或 `null`）。首块须有新鲜、静止、可接纳新块的权威测量。卡片只从同一测量语义的 `state/joint` 推理：名称和顺序必须一致，采样值须与权威反馈一致；不能只看向量维数，也不能用目标指令充当位置测量。

## 画布配置与闭环启停

- **接线与配置**：相机和 Servo 的 `state/joint` 接入 VLA；VLA 的 `control/joint` 接回同一个 Servo。八轴示例为 `joint1` 至 `joint7` 加 `gripper`；`arm` 和 `gripper` 的分组范围、顺序与模式须在模型 `control_groups` 和 Driver 描述符中对齐。在 VLA **实例**配置中选择 `sync_chunk` 模式，按相机实际话题保存 `camera_map`，按 Driver 预算设置 `sync_chunk`；弹窗可辅助填入经核对的连线信息。Core 从 Servo 描述符注入 `ready_topic` 和 `receipt_topic`，不需另画两条边。
- **启动**：识别到一对一反馈环时，Core 先启动 Servo 并核对其订阅和状态输出，再启动 VLA。命令话题来自有效 VLA 配置或工具声明，显式清空则恢复 schema 默认值，不使用画布缓存。需要运动确认时必须在 Servo 实例显式保存，不能从共享配置继承。VLA `start` 默认进入 `paused` 待命，不立即推理；收到带非空任务的 `execute` 才运行。同步状态为 `blocked` 时，`execute` 显式报错，不会自动恢复。
- **停机**：Core 先 `interrupt` VLA 使后续命令失效，再停止 Servo，最后停止 VLA。停机调用返回不等于实测已静止；旧块仍需可信终态确认，`reset_sync` 只提供给操作员。

## 四道返回门与块完成

1. 健康探测独立定期刷新带有效期的缓存。缓存未知、过期或失败不发起新推理，不阻塞正在回放的块。ROS 定时器只观察结果，不做 HTTP。推理只有一项在途；供应端超时后未返回的调用不会释放给另一项推理。
2. 返回时校验当前 `generation` 和运行状态；从最旧观测算年龄，超过 `max_infer_wait_ms` 立即拒绝。发布首步前重新核对 `state/joint` 和 `ready_topic` 的权威反馈都新鲜、两份当前实测值逐轴相等、控制权未变，再将当前实测值与冻结的推理观测比对逐轴漂移。动作块在发布任何一步前校验步数、维度、有限性；不满足任一条件整块发送 0 步。
3. 正常动作仍由 `motus.control/1` 携带 `stamp_ms`、`obs_stamp_ms`、`ttl_ms`、`seq` 和 `chunk.index/size`。同步块另带 `execution_mode`、`session_id`、`generation`、`chunk_id`、绝对 Unix `chunk_deadline_ms`、冻结测量 `obs_state`。原始 `obs_stamp_ms` 和完整原始观测引用不被刷新。Driver 首步校验接纳窗口，块内继续检查单步 TTL、序号、步长、速度、限位、仲裁和看门狗；只对同一已接纳块不重套连续模式的观测年龄上限。墙钟用于比较消息戳，单调钟保护本机时段不因墙钟回拨而延长。
4. 发完允许的步数转为等待。`receipt_topic` 上只有与 `(source, session_id, generation, chunk_id)` 匹配的 `motus.sync_chunk/1` `kind: terminal`、`status: completed`、`stationary: true` 能结束正常块。`stamp_ms` 是测量确认时刻；重复、错代、乱序、受理 ACK 和逾期的 `completed` 均不能推进。下一次推理前，每路影像和两类状态（模型状态、权威反馈）的源毫秒时间戳必须严格大于完成戳，本地接收时刻也必须晚于本地消费回执的单调时刻。缺少完成反馈进入错误停顿，不忙等，也不拿旧帧重试。即使迟到的真实 `aborted` 证明旧块已停稳，也不会自动恢复推理；需显式重启卡片。

`pause`、`interrupt`、`stop` 或新的 `execute` 使旧代推理立即失效，不等待后端响应。在同步模式，剩余未发布步也被丢弃；已发出的动作不能撤回。新任务不能覆盖尚未确认静止的旧块。传统连续模式的 `pause` 只保留已开始回放的旧计划，其仍受单步 TTL/观测年龄检查；在途或尚未接纳的结果也会被作废。Driver 断流时按原看门狗与块期限保护，不能用静默冒充取消完成。

## 约束与验证入口

- 真实完成通道须由绑定执行器信任的本地反馈桥提供。适配器必须保留未确认的终态供同一消费者恢复订阅后重收；终态丢失会保持锁闭。当前没有生产取消桥；本地 `stop` 回执不等同于机器人已停止。没有受信完成反馈不能打开该能力。
- Driver 与生产者要有可靠、同一纪元的 Unix 时钟；回拨、新鲜度丢失或错回执按失败处理。网络观测只能在下一块恢复前重新采集，不能更改旧采样戳。
- `vla_cloud` 能连接实现 `motus.vla/1` 的模型端点。部署应使用验证证书与主机身份的 HTTPS；私有 CA 应加入运行进程的受信根，不关闭校验。`api_key` 和私有 `endpoint` 是敏感配置，不随共享方案发布。同步执行是**卡片与 Driver**的协议，模型服务不认证硬件完成，也不需要实现 RTC。
- 离线入口：[八轴双相机闭环](../actucore/tests/test_vla_sync_chain.py)、[Core 画布联验](../agent-core/tests/test_vla_servo_canvas_bridge.py)、[同步协商](../actucore/tests/test_vla_sync_chunk.py)与[跨仓 Driver 联验](../actucore/tests/test_vla_sync_integration.py)（通过 `MOTUS_SYNC_DRIVER_WORKTREE` 指定独立 Driver 工作树）。这些测试使用本机回环 HTTP、内存发布器和模拟测量，不能替代真实 DDS、生产 Cloud 模型或真机验证。
