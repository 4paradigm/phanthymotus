"""手工运行的跨仓检查。用可信的配套驱动源码离线对照速度通道、分组和冲突判断。

普通单仓测试不包含另一仓的源码。修改通道常量或解析规则后须同时核对两端。
"""
import argparse
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("driver", type=Path, help="可信的驱动仓库根目录")
    root = parser.parse_args().driver.resolve()
    if not (root / "common/control/descriptor.py").is_file():
        parser.error("请指定包含 common/control/descriptor.py 的配套驱动仓库根目录")
    sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(root)]
    from plugins.control_stream import negotiate, VELOCITY_FORMATS
    from common.control import descriptor as driver

    if driver.VELOCITY_FORMATS != VELOCITY_FORMATS:
        raise SystemExit(f"速度格式不同，Core {VELOCITY_FORMATS}，驱动 {driver.VELOCITY_FORMATS}")
    core_channels = getattr(negotiate, "_OTHER_CHANNELS", None)
    driver_channels = getattr(driver, "_OTHER_CHANNELS", None)
    if core_channels is None or driver_channels is None:
        raise SystemExit(f"无法读取控制通道 _OTHER_CHANNELS，Core {core_channels}，驱动 {driver_channels}")
    if set(core_channels) != set(driver_channels):
        raise SystemExit(f"控制通道不同，Core {core_channels}，驱动 {driver_channels}")

    base = dict(control_interface="motus.control/1", mode="twist", dof=6, force_torque=None,
                joint_names="vx vy vz wx wy wz".split(),
                units=dict(linear="m/s", angular="rad/s", time="s"),
                limits=dict(lower=[-1.] * 6, upper=[1.] * 6),
                rate=dict(max_hz=30, expected_hz=15, watchdog_ms=500, max_obs_age_ms=600))
    cases = []
    for name, fmt in VELOCITY_FORMATS.items():
        cases.extend([({"resource": name}, name), ({"format": fmt}, name),
                      ({"frame": name + "_link"}, name)])
    cases.extend([({"resource": "Base"}, "拒绝"),
                  ({"format": VELOCITY_FORMATS["base"], "frame": "head_link"}, "拒绝")])
    # An omitted group format becomes an internal empty string *after*
    # parsing. On the wire an explicitly empty format is invalid on both sides.
    group = dict(name="twist", offset=0, count=6, unit="m/s", resource="base")
    cases.extend([({"groups": [group]}, "base"),
                  ({"groups": [dict(group, format="")]}, "拒绝")])
    for channel in driver_channels:
        groups = [dict(name="other", offset=0, count=6, unit="rad/s", resource=channel)]
        cases.extend([({"groups": groups, "frame": "base_link"}, None),
                      ({"groups": groups, "resource": "head"}, "拒绝")])

    for fields, expected in cases:
        desc = dict(base, **fields)
        errors = negotiate.check({"action_dim": 6, "control_mode": "twist"}, desc)
        sender = "拒绝" if errors else negotiate.velocity_resource(desc)
        try:
            targets = driver.parse_descriptor(desc).twist_targets
            # 多个互斥目标无法唯一接收标记帧。这里只核对目标判定，不代替帧收发测试。
            receiver = "拒绝" if len(targets) > 1 else next(iter(targets), None)
        except driver.DescriptorError as exc:
            if expected != "拒绝":
                raise SystemExit(f"{fields} 驱动拒绝描述，{exc}") from exc
            receiver = "拒绝"
        if not sender == receiver == expected:
            raise SystemExit(f"{fields} 预期 {expected}，Core {sender}，驱动 {receiver}")
    print(f"速度格式、资源名与 {len(cases)} 项目标判定一致")


if __name__ == "__main__":
    main()
