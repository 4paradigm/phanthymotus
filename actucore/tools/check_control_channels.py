"""发版前离线比对两仓的速度格式与资源名称，仅读取源码，不执行驱动。"""
import argparse
import ast
from pathlib import Path

CONTROL = Path(__file__).resolve().parents[1] / "plugins" / "control_stream"


def declaration(path, name):
    module = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    values = [node.value for node in module.body if isinstance(node, ast.Assign)
              and any(isinstance(t, ast.Name) and t.id == name for t in node.targets)]
    if len(values) != 1:
        raise ValueError(f"{path} 应当仅定义一次 {name}")
    return ast.literal_eval(values[0])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("driver", type=Path, help="配套驱动仓库根目录")
    descriptor = parser.parse_args().driver / "common" / "control" / "descriptor.py"
    errors = []
    for key, filename in (("VELOCITY_FORMATS", "message.py"), ("_OTHER_CHANNELS", "negotiate.py")):
        core, driver = declaration(CONTROL / filename, key), declaration(descriptor, key)
        if key == "_OTHER_CHANNELS":
            core, driver = sorted(core), sorted(driver)
        if core != driver:
            errors.append(f"{key} 不一致，Core {core!r}，驱动 {driver!r}")
    if errors:
        raise SystemExit("\n".join(errors))
    print("速度格式和其他通道名一致")


if __name__ == "__main__":
    main()
