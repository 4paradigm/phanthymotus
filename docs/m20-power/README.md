# 山猫 M20 Pro 低电量提醒与回充预检

配套 [团队第 05 期任务](https://github.com/wuyang156/wy_phanthy_team/blob/6ebdaea5bf993ac97de8fb082c6f1753f573bde6/tasks/05.md)。两份 Skill 可独立启停，共享一次电池查询。当前版本用于本地联调和现场验收准备。语音链路支持自动触发。回充在运行中的 Core 只做只读预检，授权、导航、识桩和对接仅在隔离模拟程序中演练。两项真机自测均未完成。

## 先选择要用的功能

| 用途 | 平台导入文件 | 预期结果 |
| --- | --- | --- |
| 低电量语音提醒 | [voice/platform-skill.json](voice/platform-skill.json) | 持续低电时，听到较低一块电池还剩多少电 |
| 自主回充预检 | [return/platform-skill.json](return/platform-skill.json) | Core 日志给出返程预算和设备充电状态。不会下发移动、进桩或退桩动作 |

[语音操作说明](voice/SKILL.md) 和 [回充操作说明](return/SKILL.md) 供 Codex 使用。平台只导入对应 JSON。Core 的 Skill 导入只保存定义和指令，定时查询由同一版本的 `agent-core/src/m20_power` 和 `start.py` 入口执行。缺少这两个改动的原版 Core 无法自行监测。

## 核对版本与接线

1. 先核对驱动版本和实际工具列表。[驱动主线 5317599a](https://github.com/4paradigm/phanthymotus-driver/tree/5317599ac03974d6612164b80f148c10641adaf1/deep_robotics/lynx_m20) 含 [#847](https://github.com/4paradigm/phanthymotus-driver/pull/847) 双槽电池。本地语音联调再合入 [#754 的 3e7d4877](https://github.com/4paradigm/phanthymotus-driver/pull/754)。这份组合未发布镜像。不要套用 [#729](https://github.com/4paradigm/phanthymotus-driver/pull/729) 的字段。Agent Core 基于 [9283f518](https://github.com/4paradigm/phanthymotus/tree/9283f518af30554e842f2b70674f4b9837e0211a/agent-core)。
2. 在实际获准的驱动配置中核对 `model_variant: pro`、`battery.enabled`、`basic_server.enabled` 和 `battery.stale_after_s`。语音另需已核准的音频后端、`speaker.enabled` 和可用音频硬件。配置在相应服务重启后生效。麦克风无需启用。先核对 M20 驱动 MCP ID 下的 `battery`、`native_basic_status` 和语音所需的 `speaker`，再核对 Perception 的 `tts`。只读预检无需声卡。
3. 在画布把单个运行中的 **tts → speaker** 接为 `audio/pcm-16k`。两端的 `info` 都要为 `running`，唯一的 `tts.topic_out[0].topic` 要等于 `speaker.input_topic`，例如 `/perception/tts`。不要添加第二个 TTS 实例。确认 `mouth` 资源与 `speak` 完成回执已注册。`battery` 可接 Monitor 看 `bat1_*`、`bat2_*`，不要把电池 JSON 当作朗读文本。监测器直接查 MCP，不需要把电池接到决策卡。回充预检无需给 Agent 连运动执行器。
4. 复制 [config.example.json](config.example.json) 到 Core 可读的本地路径，按实际注册 ID 填 `driver` 和 `perception`，不要填写网络地址或口令。配置 `M20_POWER_CONFIG` 为 **Core 进程内** 的该文件绝对路径。每个实例只运行一个负责监测的 Core 进程。未设置变量时无监测任务。修改配置要重启 Core，无效配置在日志报错并保持关闭。
5. 在本地 Core 的技能管理页导入所选定义，或使用现有已认证的 `POST /api/skills/import` 提交对应 JSON 对象。同定义重复导入可安全重试，改过内容的同名定义会冲突。首次导入即为可见，建议先保持项目停止。确认配置、设备权限和音路后再运行。仪表盘停用对应技能、卸载或停止项目将阻止新增提醒。对话中的 `deactivate_skill` 只移除提示词。停用不撤回已经送给 TTS 的句子，不打断其他语音。

## 设置和观测

| 参数 | 示例值 | 含义 |
| --- | --- | --- |
| `threshold_pct` / `recovery_pct` | 20 / 25 | 两个在位槽中较低的值连续两次 ≤20% 才进入提醒。21–24% 不播，达到 25% 解除。真实 0% 保留 |
| `repeat_s` | 300 秒 | 两次发送尝试至少间隔此时长，允许 10–86400 秒。超时也保留间隔，短时充电或切开关不能消除冷却。Core 进程重启后重新计时 |
| `poll_s` / `max_age_s` | 1 / 3 秒 | 每轮处理结束后的等待间隔，以及同时检查驱动年龄、接收时间与请求耗时的上限。两台主机需对时 |
| `message` | 见样例 | 可用一次 `{soc}` 插入中文数字，如“百分之二十”。也可以用固定文案。读数不代表整机综合 SOC |
| `dock` | 30、12、3、5 | 四个数依次表示触发电量、返程消耗、对接消耗、保留余量，单位为百分点。删去整个 dock 时预检显示 no_dock_config |
| `map_id` / `x_m` / `y_m` / `yaw_rad` | 0 / 1.2 / −0.4 / 0 | 仅为模拟地图中的桩前点，位置单位为米，朝向单位为弧度。现场必须换成实测坐标和经过验证的消耗上界 |

搜索 Core 日志中的 `M20 power`。先看 `min_soc_pct` 与 `charge`，再看 `voice`、`return_check` 或 `blocked`。每次取 `battery(action=query)` 的嵌套快照。槽位、质量、SOC、基础测量和摘要必须一致。接收时间不变的缓存不计入两次确认。原本有源时间戳后突然缺失、倒退或重复将暂停判断。源时钟重置时检查驱动再重启监测。无源时间戳的设备只能验证驱动接收时间及读数年龄。

低电时查 `native_basic_status({})` 的 1002/6 应答。参照 [#739](https://github.com/4paradigm/phanthymotus-driver/pull/739) 的原厂状态，0 为空闲，1 为前往，2 为设备报告充电，3 为退出，4 为故障，5 为在桩未充。只有 0 可播。其他状态或异常回执禁止播报，电流符号不作为判断依据。现场须核实固件映射。不能把 ROS `charge_status` 原始数值套用该枚举。

看到 `confirming` 后，下一份独立低值才检查音路。播报前再查两卡和启用状态。`queued` 仅代表受理，`cooldown` 表示处于间隔内，`mouth_busy` 表示已有语音占用。不要手工清空共享资源。查 `speaker.info` 的写入帧、丢帧和最后错误，再由现场人员确认实际发声。

后台提醒只与占用同一语音资源的操作互斥，独立于主 Agent 的动作顺序。仅在 TTS 确认入队后把文案交给 Core 的回声过滤。日志中的 `acp` 表示此条播报的回执。收到匹配动作的完成报告且帧数为正时记为 `completed`，不代表硬件已发声。取消、失败和零帧分别记为 `cancelled`、`failed` 或 `error`、`no_frames`。回执长期未到、已被回收或内容不完整时显示 `completion_unconfirmed`。

## 回充的执行界限

示例中 30% 进入预检窗口，20% 刚好满足 12 + 3 + 5 的预算，19% 显示 `insufficient_budget`。满足条件仅显示 `low_battery_read_only`。真实电量消耗待现场测定。程序没有向底盘下发指令的通道。

[导航 #752](https://github.com/4paradigm/phanthymotus-driver/pull/752) 仍缺经核实的目标关联与到达反馈。[充电控制 #749](https://github.com/4paradigm/phanthymotus-driver/pull/749) 的原厂对接和共享互锁尚未完成真机验证。主线 `charging.info` 返回 ready 不能证明有互锁，`stop_charging` 会退桩，不能用于取消。停用预检无法代替现场急停。

在 Core 仓库根目录运行以下离线检查。模拟程序不连接 MCP、ROS 或电机。它演练一次性授权、虚拟底盘独占、桩前目标关联、识桩、进桩与连续两次原厂充电报告加独立模拟入流。过期、失联、急停或取消会锁定模拟任务，`sim_stop_unconfirmed` 表示仍需核对停稳。无自动重试、出桩或恢复原任务。

```sh
python -m pytest -q agent-core/tests/test_m20_power.py agent-core/tests/test_m20_return.py
cd agent-core/src
python -m m20_power.return_plan
```

## 真机验收仍缺的证据

- 语音先核对实际运行的 Core、驱动和 Perception 镜像、接线与双槽读数。经许可在静止工况下，以真实电池触发两次，并用时间戳证明间隔。录像记录听到的文案、充电解除和停用，另核对恢复和断流。
- 回充先分别验收导航、识桩、跨任务底盘互锁、进桩、独立充电反馈、取消、急停与失联处置。保留真实结果后再开发动作接入。经独立操作授权后，才可在已知地图现场验证低电触发到自主返程、进桩、稳定充电的全过程。导航到达、控制回执和模拟结果均不能替代这一项。
