"""JetPack 7.1 (L4T R38.x, Jetson Thor) deploy fragment, config overlay & tooling.

Mirrors test_driveos_image.py to guarantee full card parity, zero host library
mounts, consistent acc_arch resolution, and valid hash-pinned requirements.

Run: PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest perception/tests/test_jp71_image.py -q
"""

from __future__ import annotations

import importlib.util
import subprocess
from pathlib import Path

import pytest

yaml = pytest.importorskip("yaml")

REPO_ROOT = Path(__file__).resolve().parents[2]
PERCEPTION = Path(__file__).resolve().parents[1]
JP71 = PERCEPTION / "deploy" / "jp71"


@pytest.fixture(scope="module")
def service():
    return yaml.safe_load((JP71 / "service.yml").read_text())["perception"]


@pytest.fixture(scope="module")
def config():
    spec = importlib.util.spec_from_file_location("merge_config_jp71", PERCEPTION / "deploy" / "merge_config.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.merge(
        yaml.safe_load((PERCEPTION / "config.yaml").read_text()),
        yaml.safe_load((JP71 / "config.yaml").read_text()),
    )


def test_gpu_comes_from_the_nvidia_runtime_and_cuda_init_has_sys_nice(service):
    assert service["runtime"] == "nvidia"
    assert "SYS_NICE" in service.get("cap_add", [])
    assert service["image"] == "__IMAGE__"


def test_no_host_library_or_ros_mounts(service):
    """CUDA 13, cuDNN 9, TensorRT 10 and ROS 2 Jazzy live in jetson-base:jp71-jazzy.
    Mounting host libs would break portability across JetPack 7.1 robots."""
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


def test_every_card_of_the_shared_config_is_still_there(config):
    shared = yaml.safe_load((PERCEPTION / "config.yaml").read_text())["plugins"]
    assert set(config["plugins"]) == set(shared)


def test_tts_preserves_all_engines_and_default_has_verified_jp71_bundle(config):
    from plugins.tts import ENGINE_MODEL_DIRS, TTS_ENGINES
    from utils.model_downloader import DEPTHART_MODEL_BUNDLES, KOKORO_TRT_ARCHIVES

    tts = config["plugins"]["tts"]
    assert tts["engine"] in tts["available_engines"]
    assert set(tts["available_engines"]) == set(TTS_ENGINES)
    assert tts["model_dir"] == ENGINE_MODEL_DIRS[tts["engine"]]
    for engine in ("phanthyvoice-multi", "phanthyvoice-zh-en"):
        assert "jp71" in KOKORO_TRT_ARCHIVES[engine]
        entry = KOKORO_TRT_ARCHIVES[engine]["jp71"]
        assert entry["size"] > 0 and len(entry["sha256"]) == 64
    assert "jp71" in DEPTHART_MODEL_BUNDLES
    assert "depthart.onnx" in DEPTHART_MODEL_BUNDLES["jp71"]["files"]


def test_device_defaults_match_thor_characteristics(config):
    plugins = config["plugins"]
    assert plugins["tts"]["device"] == "gpu"
    assert plugins["face_recognition"]["device"] == "auto"
    assert plugins["asr"]["device"] == "cpu"
    assert plugins["speaker_recognition"]["device"] == "cpu"


def test_requirements_lock_is_strictly_hash_pinned_and_has_no_driveos_wheels():
    shared_lock = PERCEPTION / "deploy" / "requirements.cp312.lock"
    lines = [
        line.strip()
        for line in shared_lock.read_text().splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    assert len(lines) >= 40
    for line in lines:
        assert "--hash=sha256:" in line, line
        assert "dos70" not in line, line
    for cuda_lock, expected_tag in (
        (JP71 / "requirements.cuda.lock", "/jp71/"),
        (PERCEPTION / "deploy" / "driveos" / "requirements.cuda.lock", "/dos70/"),
    ):
        cuda_lines = [
            line.strip()
            for line in cuda_lock.read_text().splitlines()
            if line.strip() and not line.strip().startswith("#")
        ]
        assert len(cuda_lines) == 2, cuda_lock
        for line in cuda_lines:
            assert "--hash=sha256:" in line and expected_tag in line, (cuda_lock, line)


def test_every_pinned_hash_is_a_full_sha256():
    # `--require-hashes` cannot match a truncated digest, so one typo fails the
    # pip step of every image built from that lock — and nothing short of a
    # real build would notice (a 63-digit Distance hash once did exactly that,
    # to both the DRIVE OS 7 and the JetPack 7.1 lines at once).
    import re

    locks = sorted((PERCEPTION / "deploy").rglob("*.lock"))
    assert locks
    for lock in locks:
        for digest in re.findall(r"--hash=sha256:(\S+)", lock.read_text()):
            assert re.fullmatch(r"[0-9a-f]{64}", digest), (lock.name, digest)


def test_build_common_registers_jp71_under_the_jp7_major():
    out = subprocess.check_output(
        [
            "bash",
            "-c",
            f'source "{REPO_ROOT / "deploy" / "build_common.sh"}" && jetpack_vars 7.1 && echo "$JP_ARG|$ACC_ARCH"',
        ],
        text=True,
    ).strip()
    # resource-center stores the major and reads the minor off the tag suffix
    # (lib/arch.ts minorMatches); a minor here would only be folded away.
    assert out == "71|jetson-jp7"


def test_jp71_tensorrt_and_whisper_bundles_are_complete():
    from utils import install_whisper_turbo as wt
    from utils.model_downloader import (
        ACTION_MODEL_BUNDLES,
        DEPTH_MODEL_BUNDLES,
        HAND_MODEL_BUNDLES,
        OCR_MODEL_BUNDLES,
        POSE_MODEL_BUNDLES,
        VITS2_MODEL_ARCHIVES,
        VOP_MODEL_BUNDLES,
    )

    for table in (
        OCR_MODEL_BUNDLES,
        DEPTH_MODEL_BUNDLES,
        POSE_MODEL_BUNDLES,
        HAND_MODEL_BUNDLES,
        ACTION_MODEL_BUNDLES,
        VOP_MODEL_BUNDLES["yoloe-26s-seg"],
        VOP_MODEL_BUNDLES["ovdeim-m-768"],
    ):
        assert "jp71" in table
        for meta in table["jp71"]["files"].values():
            assert meta["size"] > 0 and len(meta["sha256"]) == 64

    vits2 = VITS2_MODEL_ARCHIVES["jp71"]
    assert vits2["archive"].endswith(".tar.gz")
    assert vits2["size"] > 0 and len(vits2["sha256"]) == 64

    assert "jp71" in wt.RUNTIMES
    names = set(wt.JP71_RUNTIME)
    assert "jp71/bin/whisper_turbo_worker" in names
    assert {"libggml.so", "libggml-base.so", "libggml-cpu.so", "libggml-cuda.so", "libwhisper.so"} == {
        n.rsplit("/", 1)[1].split(".so.")[0] + ".so" for n in names if "/lib/" in n
    }
    for pin in wt.JP71_RUNTIME.values():
        assert pin["size"] > 0 and len(pin["sha256"]) == 64


def test_shared_thor_tooling_is_consolidated_without_per_line_duplicates():
    """Shared compile/smoke/build helpers live once in perception/tools/ and
    perception/deploy/, never duplicated across driveos/ and jp71/."""
    for name in (
        "build_engine.py",
        "build_vits2_models.py",
        "export_onnx.py",
        "prepare_ocr_classifier.py",
        "smoke.py",
    ):
        assert (PERCEPTION / "tools" / name).is_file(), name
    for name in ("merge_config.py", "share_onnxruntime.py", "requirements.cp312.lock"):
        assert (PERCEPTION / "deploy" / name).is_file(), name
    for line_dir in (JP71, PERCEPTION / "deploy" / "driveos"):
        assert not (line_dir / "tools").exists(), line_dir
        assert not (line_dir / "merge_config.py").exists(), line_dir
        assert not (line_dir / "share_onnxruntime.py").exists(), line_dir
        assert not (line_dir / "requirements.lock").exists(), line_dir
    for doc in (
        PERCEPTION / "deploy" / "driveos" / "README.md",
        JP71 / "README.md",
        *(REPO_ROOT / "deploy" / "driveos-builder").glob("*"),
        *(REPO_ROOT / "deploy" / "jp71-builder").glob("*"),
    ):
        if doc.is_file():
            text = doc.read_text()
            assert "deploy/driveos/tools" not in text, doc
            assert "deploy/jp71/tools" not in text, doc


def test_share_onnxruntime_links_matching_files_and_rejects_version_mismatch(tmp_path):
    """share_onnxruntime.py must link identical ORT libs and fail loudly if
    sherpa-onnx bundles a different libonnxruntime.so.<ver> instead of silently
    leaving duplicate copies in the image."""
    spec = importlib.util.spec_from_file_location(
        "share_onnxruntime", PERCEPTION / "deploy" / "share_onnxruntime.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    ort_dir = tmp_path / "ort"
    sherpa_dir = tmp_path / "sherpa"
    ort_dir.mkdir()
    sherpa_dir.mkdir()
    for name, payload in (
        ("libonnxruntime.so.1.23.2", b"ort-main"),
        ("libonnxruntime_providers_cuda.so", b"ort-cuda"),
        ("libonnxruntime_providers_shared.so", b"ort-shared"),
    ):
        (ort_dir / name).write_bytes(payload)
    for name, payload in (
        ("libonnxruntime.so", b"ort-main"),
        ("libonnxruntime.so.1", b"ort-main"),
        ("libonnxruntime.so.1.23.2", b"ort-main"),
        ("libonnxruntime_providers_cuda.so", b"ort-cuda"),
        ("libonnxruntime_providers_shared.so", b"ort-shared"),
    ):
        (sherpa_dir / name).write_bytes(payload)

    linked, ort_main = mod.link_shared_onnxruntime(str(ort_dir), str(sherpa_dir))
    assert linked == 5 and ort_main == "libonnxruntime.so.1.23.2"
    for name in (
        "libonnxruntime.so",
        "libonnxruntime.so.1",
        "libonnxruntime.so.1.23.2",
        "libonnxruntime_providers_cuda.so",
        "libonnxruntime_providers_shared.so",
    ):
        assert (sherpa_dir / name).is_symlink()

    # Now plant an unexpected ORT version in a fresh sherpa dir — must fail hard.
    bad_sherpa = tmp_path / "bad_sherpa"
    bad_sherpa.mkdir()
    (bad_sherpa / "libonnxruntime.so.1.22.0").write_bytes(b"old-ort")
    (bad_sherpa / "libonnxruntime_providers_cuda.so").write_bytes(b"ort-cuda")
    (bad_sherpa / "libonnxruntime_providers_shared.so").write_bytes(b"ort-shared")
    with pytest.raises(RuntimeError, match="unexpected libonnxruntime"):
        mod.link_shared_onnxruntime(str(ort_dir), str(bad_sherpa))


JAZZY_LINES = ("driveos", "jp71")


@pytest.mark.parametrize("component", ["perception", "actucore"])
def test_one_jazzy_dockerfile_serves_every_thor_line(component):
    """DRIVE OS 7 and JetPack 7.1 build from one Dockerfile.jazzy, picked per
    line by LINE, so the two can no longer drift apart. Each line must have
    every file that Dockerfile copies out of its directory, the Dockerfile must
    accept exactly the lines the build scripts pass, and BASE_IMAGE must have
    no default (a build that forgot it would put one line's app on the other's
    base). It also keeps the historical guard: the compose fragment must land
    at /deploy/service.yml, or DDS isolation is silently stripped."""
    import re

    dockerfile = (REPO_ROOT / component / "Dockerfile.jazzy").read_text()
    assert not (REPO_ROOT / component / "Dockerfile.driveos").exists()
    assert not (REPO_ROOT / component / "Dockerfile.jp71").exists()
    assert re.search(r"^ARG BASE_IMAGE$", dockerfile, re.M), "BASE_IMAGE must not have a default"
    assert f"COPY {component}/deploy/${{LINE}}/service.yml /deploy/service.yml" in dockerfile
    accepted = re.search(r'case "\$\{LINE\}" in ([\w|]+)\)', dockerfile).group(1).split("|")
    assert sorted(accepted) == sorted(JAZZY_LINES)

    per_line = sorted(set(re.findall(rf"{component}/deploy/\$\{{LINE\}}/(\S+)", dockerfile)))
    for line in JAZZY_LINES:
        for name in per_line:
            assert (REPO_ROOT / component / "deploy" / line / name).is_file(), (line, name)

    script = (REPO_ROOT / "deploy" / f"build_{component}.sh").read_text()
    assert sorted(re.findall(r'"LINE=(\w+)"', script)) == sorted(JAZZY_LINES)
    assert script.count(f'DOCKERFILE="${{REPO_ROOT}}/{component}/Dockerfile.jazzy"') == len(JAZZY_LINES)
