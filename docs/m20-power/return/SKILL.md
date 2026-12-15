---
name: m20-return-check
description: 山猫 M20 Pro 自主回充预检的配置、运行和离线核对。核对较低电池是否进入返桩窗口，提示余量不足或必要条件缺失。只读。
---

# 山猫 M20 Pro 自主回充预检

用户询问返程条件或低电回充时，明确当前仅支持只读预检。运行已设置 M20_POWER_CONFIG 的配套 Core，在仪表盘启用本技能并运行项目。低电提醒开关独立。电池可接 Monitor，无需连接任何运动执行器。配置文件 dock 中使用已知地图 0 的桩前位置 x_m、y_m 和朝向 yaw_rad，按现场验证的最坏情形填写 travel_pct、dock_pct、reserve_pct 和提前触发值 threshold_pct。示例只有模拟意义，修改后重启 Core。

监测器只读 battery(action=query) 和 native_basic_status({})。检查两槽均在位、数值及时有效，取较低的 SOC。原厂状态 0 才检查返程，2 只说明设备报告充电，5 表示在桩未充。low_battery_read_only 表示达到阈值且覆盖预算，insufficient_budget 表示余量不够，两者都不授权移动。旧 ROS charge_status 的原始码不能直接按原生枚举解释。

禁止调用 navigation、charging、motion 或尝试改写互锁。若要求实际回充，请说明缺少的现场验收和本次授权。停止项目或停用本技能只停止预检，不能替代急停。离线演练在独立模拟程序运行，不向机器人传送指令。仅在目标关联到达、识别同一充电桩后才模拟进桩，连续两次报告充电并有独立入流证据才算模拟成功。

先核对同级的 `platform-skill.json` 和上一级 [说明](../README.md)。运行时使用 `agent-core/src/m20_power`，配置示例为 [config.example.json](../config.example.json)。每次只按授权处理本地、平台和真机中对应的部分。记录版本、卡片返回值和测试环境，离线结果单列。在 agent-core/src 运行 `python -m m20_power.return_plan`，确认成功和在桩未充两个分支。
