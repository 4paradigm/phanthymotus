"""The DRIVE OS (Thor, AgiBot A3 ADU) image's deploy fragment and config overlay.

The fragment is the deployment — agent-core merges `/deploy/service.yml` out of
the image into the host compose file — and the overlay decides which engines
the cards offer. Neither is exercised by any other test.

Run: PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest perception/tests/test_driveos_image.py -q
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

yaml = pytest.importorskip("yaml")

PERCEPTION = Path(__file__).resolve().parents[1]
DRIVEOS = PERCEPTION / "deploy" / "driveos"


@pytest.fixture(scope="module")
def service():
    return yaml.safe_load((DRIVEOS / "service.yml").read_text())["perception"]


@pytest.fixture(scope="module")
def config():
    spec = importlib.util.spec_from_file_location("merge_config", PERCEPTION / "deploy" / "merge_config.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.merge(yaml.safe_load((PERCEPTION / "config.yaml").read_text()),
                        yaml.safe_load((DRIVEOS / "config.yaml").read_text()))


def test_gpu_comes_from_the_nvidia_runtime_and_cuda_init_has_sys_nice(service):
    assert service["runtime"] == "nvidia"
    assert "SYS_NICE" in service.get("cap_add", [])


def test_no_host_library_or_ros_mounts(service):
    """CUDA, TensorRT and ROS are in driveos-base. A host mount of any of them
    ties the image to one machine's install — what the first A3 image did."""
    for mount in service.get("volumes") or []:
        host = mount.split(":")[0]
        assert not host.startswith(("/opt/ros", "/usr/local/cuda", "/usr/lib/aarch64-linux-gnu")), mount


def test_dds_profile_and_model_dir_are_mounted(service):
    mounts = service.get("volumes") or []
    assert any("dds-local.xml" in m for m in mounts)
    assert any(m.split(":")[1].rstrip("/") == "/models" for m in mounts if ":" in m)
    env = dict(e.split("=", 1) for e in service["environment"])
    assert env["ROS_DOMAIN_ID"] == "42"
    assert env["FASTRTPS_DEFAULT_PROFILES_FILE"] == "/opt/phanthy-motus/dds-local.xml"


def test_tts_offers_only_engines_that_run_on_this_line(config):
    from plugins.tts import ENGINE_MODEL_DIRS, TTS_ENGINES
    tts = config["plugins"]["tts"]
    assert tts["engine"] in tts["available_engines"]
    assert set(tts["available_engines"]) <= set(TTS_ENGINES)
    # VITS2 and the phanthyvoice voices (ONNX release, KokoroORT) have dos70 releases
    from utils.model_downloader import KOKORO_TRT_ARCHIVES, VITS2_MODEL_ARCHIVES
    assert "dos70" in VITS2_MODEL_ARCHIVES and "vits2-zh-en" in tts["available_engines"]
    for engine, archives in KOKORO_TRT_ARCHIVES.items():
        assert (engine in tts["available_engines"]) == ("dos70" in archives), engine
    # model_dir follows the configured engine; the shared default is VITS2's
    assert tts["model_dir"] == ENGINE_MODEL_DIRS[tts["engine"]]


def test_every_card_of_the_shared_config_is_still_there(config):
    shared = yaml.safe_load((PERCEPTION / "config.yaml").read_text())["plugins"]
    assert set(config["plugins"]) == set(shared)


def test_device_defaults_follow_the_a3_measurements(config):
    """GPU where it measured faster on the A3, cpu where the int8 models are slower."""
    plugins = config["plugins"]
    assert plugins["tts"]["device"] == "gpu"
    assert plugins["face_recognition"]["device"] == "auto"
    assert plugins["asr"]["device"] == "cpu"
    assert plugins["speaker_recognition"]["device"] == "cpu"
