"""What the compose fragment shipped inside the image has to say.

agent-core reads `/deploy/service.yml` out of the image and merges it into the
host's docker-compose.yml, so this file *is* the deployment. A line missing
here is a line missing on every robot, and the failures it causes do not look
like deployment failures.

Run: PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest tests/test_deploy_fragment.py -q
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import pytest

yaml = pytest.importorskip("yaml")

DEPLOY = Path(__file__).resolve().parents[1] / "deploy"
# One fragment per platform line: the JetPack images ship deploy/service.yml,
# the DRIVE OS image deploy/driveos/service.yml. Every rule here holds for both.
FRAGMENTS = [DEPLOY / "service.yml", DEPLOY / "driveos" / "service.yml"]
A3_DEPLOY = DEPLOY / "a3-thor"


@pytest.fixture(scope="module", params=FRAGMENTS, ids=["jetson", "driveos"])
def service(request):
    return yaml.safe_load(request.param.read_text())["actucore"]


def test_the_container_asks_for_the_nvidia_runtime(service):
    """Without it there is no GPU, whatever `privileged` and /dev:/dev suggest.

    The L4T base ships zero-length placeholders for the driver libraries and
    only the nvidia runtime bind-mounts the host's real ones over them. Missing,
    `torch.cuda.is_available()` is False and a local VLA provider falls back to
    CPU — announced in a single warning line that nobody reads, after which a
    450M-parameter policy runs on an Orin's CPU at a rate no arm can use.
    Measured on a Tianyi before this line existed.
    """
    assert service.get("runtime") == "nvidia"


def test_the_dds_profile_is_mounted(service):
    """A DDS container without it isolates itself: the robot hears nothing."""
    mounts = service.get("volumes") or []
    assert any("dds-local.xml" in m for m in mounts)


def test_the_model_directory_is_mounted(service):
    """Weights are fetched at runtime; without this they live in the container
    and are re-downloaded — gigabytes — on every deploy."""
    mounts = service.get("volumes") or []
    assert any(m.split(":")[1].rstrip("/") == "/models"
               for m in mounts if ":" in m)


def test_the_image_is_the_placeholder_the_console_substitutes(service):
    assert service["image"] == "__IMAGE__"


def test_a3_thor_navi_deploy_uses_the_motus_local_ros_domain():
    service = yaml.safe_load((A3_DEPLOY / "service.yml").read_text())["actucore"]
    assert service["image"] == "__IMAGE__"
    assert service["network_mode"] == "host"
    assert "ROS_DOMAIN_ID=42" in service["environment"]
    assert "RMW_IMPLEMENTATION=rmw_fastrtps_cpp" in service["environment"]
    assert "FASTRTPS_DEFAULT_PROFILES_FILE=/opt/phanthy-motus/dds-local.xml" in service["environment"]
    assert "/opt/phanthy-motus/dds-local.xml:/opt/phanthy-motus/dds-local.xml:ro" in service["volumes"]


def test_a3_thor_config_exposes_the_existing_navi_card(monkeypatch):
    actucore = A3_DEPLOY.parents[1]
    monkeypatch.syspath_prepend(str(actucore))
    monkeypatch.setenv("CONFIG_PATH", str(A3_DEPLOY / "config.yaml"))
    monkeypatch.setitem(sys.modules, "logsafe", SimpleNamespace(install=lambda: None))
    monkeypatch.setitem(sys.modules, "rclpy.executors", ModuleType("rclpy.executors"))
    spec = importlib.util.spec_from_file_location("actucore_a3_test_main", actucore / "main.py")
    main = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(main)

    cfg = main._load_config()
    assert cfg["plugins"]["navi"]["require_camera_stamps"] is True
    bundle = main.ActuCoreBundle(cfg, executor=None)
    assert cfg["mcp_port"] == 15730
    [card] = bundle.get_all_tools()
    assert card["name"] == "navi"
    assert card["topic_out"][0]["format"] == "control/velocity"
    assert bundle.dispatch("navi", {"action": "info"})["state"] == "idle"
