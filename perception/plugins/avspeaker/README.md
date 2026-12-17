# 可见发言人定位与原地转向

Perception 的 avspeaker 根据人声活动和连续唇动选择唯一候选。多人同时动嘴、静音、回放、跟踪歧义或无人时不提供目标。匿名编号只在短时跟踪内有效。单声道无法证明声音来源，画外人说话与画内人同步动嘴仍可能误判。

## 部署和接线

1. 从仓库根目录构建 Perception，使用 perception/Dockerfile.jetson 和构建参数 JP_VERSION=61、ENABLE_AVSPEAKER=1。默认关闭。独立进程使用 /usr/bin/python3 -S 和 /opt/avspeaker，避免覆盖主环境的 NumPy。requirements.avspeaker.txt 的 22 个 CPython 3.10 Linux ARM64 兼容 wheel 在 PyPI 的压缩文件合计 99,884,095 字节。解包条目合计 254,310,740 字节，不代表镜像增量。使用 `ENABLE_AVSPEAKER=1 ./deploy/build_perception.sh --jp-version 6.1` 传入开关，pip 校验每个 wheel 的 SHA256。该版本的 mediapipe 顶层模块同时导入 solutions 和 tasks，单换 FaceLandmarker 仍会加载绘图库。构建时检查 FaceMesh 并打印安装目录大小。实际镜像增量仍需在同一基线分别构建开关两版并比较 docker image inspect 的 Size。
2. 启用 perception/config.yaml 的 plugins.avspeaker.enabled 和 actucore/config.yaml 的 plugins.speaker_facing.enabled。Q1 用 mic.publish_playback_level 开启回放电平。各节点需时钟同步：消费端对生产者时钟超前有 50 ms 容忍（earliness），超前的帧不丢弃；滞后仍按各窗口上限拒绝。
3. 将 image/jpeg、audio/pcm-16k 和可选的 motus.playback_level/1 连接到 avspeaker。后者是 std_msgs/String JSON，提供秒级 Unix timestamp 和 rms_s16。视频和音频使用消息头时间。连接 /perception/avspeaker/events 到 speaker_facing。输出为 std_msgs/String JSON，schema 为 motus.visible_speaker/1，包含 timestamp、reference、audio、reason、target，仅 speaking 时包含归一化横坐标 x，左边为 0。
4. 启动数据源及两张处理卡，用 {"action":"follow","seconds":10} 空跑。info 返回 proposed_yaw_rad_s。空跑不发布速度。follow 返回唯一 action_id，执行期间占用 base。到时上报 completed，仅代表时段结束。检查 observed_speaker 判断是否发现过候选。取消、停止、事件异常或掉流超时上报 failed，并附原因。ACP 回执不证明底盘物理停止。
5. 当前版本仅允许空跑：follow 带 `dry_run: false` 一律拒绝。后续实机验收依赖兼容的 base_link 速度执行器（Q1 见 phanthymotus-driver #833）。需记录设备、方向、时延、回放抑制、急停、互斥、取消及断流后的实际停车和 ACP 回执，完成评审再开放。

## 阈值依据

以下是离线设计估值，未在真机标定。

- 人脸眼距至少 24 像素用于排除低分辨率唇部。0.45 秒窗口内至少三次差分，至少两次唇间距变化达到眼距的 0.022，累计达到 0.085，观察跨度至少 0.16 秒且最近 0.16 秒仍有变化，用于过滤静态张嘴和单帧抖动。五个 20 ms 音频块中至少三个且最后一个满足 VAD 与 RMS ≥120，降低短噪声触发。回放门限 50 s16 是低电平抑制初值，需结合现场底噪调整。
- 横向偏差超过画宽 10% 才开始，降至 5.5% 停止，形成滞回。2 秒内换人要求 0.35 秒连续证据，避免插话引起摆动。建议速度上限 0.30 rad/s，每个 100 ms 周期增加至多 0.04 rad/s（首步可达到下游最小可动速度），同时服从下游上下界与步长，允许立即归零。
- 频率与 watchdog 由下游 twist 描述符协商：卡片自身不超过 10 Hz，下游声明更低的 max_hz 时按更严格的值采纳，TTL 按采纳后的频率计算两周期并受下游限制；watchdog 必须不短于采纳频率的一个命令周期（低于该值的声明会拒绝——命令会在下一周期到达前过期，流式断供），更长的声明无害，TTL 始终受 watchdog 封顶。观测最多保留 250 ms 或下游更短上限。迟到、乱序及早于当前时钟 50 ms 以上的帧不续期，过期归零，连续 1 秒无有效输入结束。

## 回放参考协议

先合入 [Q1 驱动 #917](https://github.com/4paradigm/phanthymotus-driver/pull/917)，默认关闭输出。部署消费端后再启用并连接。示例为 `{"schema":"motus.playback_level/1","timestamp":1797417867.22,"rms_s16":50}`。时间为 Unix 秒，rms_s16 指双通道原始有符号 16 位采样值的均方根，范围 0 至 32768。字段名已约定单位，若额外提供 unit，只接受 s16。

连接参考后，协议错误、过期或不同步的参考不能用于配对。最近 300 ms 内任一有效电平达到 50 时标记回放，不选择发言人。该阈值需在设备上校准。

## 多人连续对话与轨迹路由（可选）

1. 将 avspeaker 的 `motus.visible_speaker/1` 输出接到 ASR 的可选 `data/json` 端口，同时连接 PCM。仅在 `asr_kws_dialogue` 连续对话模式下生效。ASR 会按整段语音采集时间窗口 `[audio_start_ts, audio_end_ts]`（而非转写返回时刻）将 `avspeaker` 事件绑定为 `av_dialogue`（`bound` / `ambiguous` / `overlap` / `unavailable`），并在短暂停顿（≤2 s）期间保留可见人脸几何位置同时清空唇动历史，避免停顿续说丢失轨迹或旧位置误转。
2. Agent Core 仅对 `av_dialogue.source_topic` 与当前 DDS 来源匹配且包含会话 ID 的轮次启用。未接线时保持原流程。Q1 屏幕反馈另需开启 `expression.lifecycle_hooks`，语音不会自动触发身体手势。
   - 仅在唯一绑定的 `mouth` 语音端点上执行低延迟社交应答（唤醒空喊/“你在听吗”）或“打断一下”播报中断（纯打断短语只请求中断播报，不另开 LLM 轮次）；多端点或非 `mouth` 资源一律退回常规流程，不跨设备广播。
   - 多人同时发言或轨迹歧义（`ambiguous`）只走口头澄清话术，不将混合转写作为工具命令执行。
   - 连续对话忙时去重同时比较 `(text, session_id, speaker/track)`，避免同一会话中不同发言人问同一问题被误判重复而漏答。
   - ActuCore `speaker_facing` 在同会话切换新发言人时要求持续新证据（0.35 s）后再转向，期间保持静止。

## 离线回归

分别在 perception、actucore 和 agent-core 目录运行以下命令，确保对应目录位于 Python 导入路径中。

    python -B -m unittest discover -s tests -p test_avspeaker.py
    python -B -m pytest tests/test_asr_dialogue.py tests/test_asr_dialogue_node.py
    python -B -m unittest discover -s tests -p test_speaker_facing.py
    PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest tests/test_av_dialogue.py tests/test_steer_judge.py
