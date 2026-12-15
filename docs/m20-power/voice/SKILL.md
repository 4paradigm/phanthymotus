---
name: m20-low-battery-voice
description: 山猫 M20 Pro 低电量语音提醒的配置、运行和离线核对。双槽电量连续偏低时，播报较低一块的剩余电量，并限制提醒频率。
---

# 山猫 M20 Pro 低电量语音提醒

用户询问低电提醒、要求启用、检查或关闭时使用。先确认已安装本版监测程序，Core 进程设置 M20_POWER_CONFIG 指向现场确认的 JSON，并已重启。启停由仪表盘技能开关及项目运行状态共同控制。仅加载这些文字无法启动监测。要关闭请停用本技能或停止项目，勿打断全局语音。

画布只保留一路运行中的 tts，audio/pcm-16k 输出接本机 speaker 的同格式输入。battery 可接监控，绝不能接到 tts 的文本输入。低电时由后台程序读取 battery(action=query) 的两槽新鲜快照，再查 native_basic_status({}) 的 1002/6 BasicStatus.Charge。只在结果完整、空闲、连续两份独立低值且间隔已到时，核实 tts 和 speaker 的 info 与唯一话题。复核电量、充电、项目和技能后，由程序调用 tts(action=speak,text=配置文案)。不要在对话里轮询或重复调用 speak。样例阈值20%，恢复25%，间隔300秒。修改 JSON 后重启 Core。{soc} 表示较低一槽的中文百分数数值。

无数据、部分槽、过期、错误、充电、音路不明确时保持静默，报告最后一次可核对的状态。queued 仅为排队，帧数增长仅为写入，需现场听检。禁止推断整机续航、自动回充、改音量或启动底盘。

先核对同级的 `platform-skill.json` 和上一级 [说明](../README.md)。运行时使用 `agent-core/src/m20_power`，配置示例为 [config.example.json](../config.example.json)。每次只按授权处理本地、平台和真机中对应的部分。记录版本、卡片返回值和测试环境，离线结果单列。用 `agent-core/tests/test_m20_power.py` 复测过期、充电、解除、重入和停用逻辑。
