"""The A3 Thor Perception target must stay a vop-only CPU deployment."""

from __future__ import annotations

from pathlib import Path
import re

import pytest

yaml = pytest.importorskip("yaml")

DEPLOY = Path(__file__).resolve().parents[1] / "deploy" / "a3-thor"


def _read(name: str) -> str:
    return (DEPLOY / name).read_text(encoding="utf-8")


def test_config_enables_only_the_onnx_vop_card():
    cfg = yaml.safe_load(_read("config.yaml"))
    plugins = cfg["plugins"]
    assert plugins["vop"]["enabled"] is True
    assert plugins["vop"]["backend"] == "onnx"
    assert plugins["vop"]["model"].endswith(".onnx")
    assert plugins["vop"]["verify_onnx_bundle"] is True
    for name in ("echo_cancellation", "audio_mixer", "asr", "tts", "visual_depth"):
        assert plugins[name]["enabled"] is False


def test_service_uses_the_motus_domain_and_model_mount():
    service = yaml.safe_load(_read("service.yml"))["perception"]
    assert service["image"] == "__IMAGE__"
    assert service["network_mode"] == "host"
    assert "ROS_DOMAIN_ID=42" in service["environment"]
    assert "FASTRTPS_DEFAULT_PROFILES_FILE=/opt/phanthy-motus/dds-local.xml" in service["environment"]
    assert "/opt/phanthy-motus/dds-local.xml:/opt/phanthy-motus/dds-local.xml:ro" in service["volumes"]
    assert "/opt/phanthy-motus/models:/models" in service["volumes"]


def test_image_is_jazzy_and_ships_onnxruntime():
    dockerfile = _read("Dockerfile")
    assert "ros:jazzy-ros-base-noble" in dockerfile
    assert "onnxruntime" in dockerfile
    assert "--require-hashes -r /tmp/a3-perception-requirements.lock" in dockerfile
    entries = [line for line in _read("requirements.lock").splitlines()
               if line and not line.startswith("#")]
    assert any(line.startswith("onnxruntime==") for line in entries)
    assert any(line.startswith("numpy==") for line in entries)
    assert all(re.fullmatch(r"[\w-]+==[\d.]+ --hash=sha256:[0-9a-f]{64}", line) for line in entries)
    assert "VOP_MODEL_DIR=/models/vop" in dockerfile
