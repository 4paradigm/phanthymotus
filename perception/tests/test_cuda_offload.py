"""Unit tests for automatic OpenCV/RTAB-Map CUDA offload selection."""

from pathlib import Path
import sys

PERCEPTION_ROOT = Path(__file__).resolve().parents[1]
if str(PERCEPTION_ROOT) not in sys.path:
    sys.path.insert(0, str(PERCEPTION_ROOT))


def test_cuda_available_respects_disable_env(monkeypatch):
    from utils import cv2_compat

    cv2_compat.cuda_available.cache_clear()
    monkeypatch.setenv("MOTUS_DISABLE_CUDA", "1")
    assert cv2_compat.cuda_available() is False
    cv2_compat.cuda_available.cache_clear()


def test_estimator_parameters_enable_cuda_when_available(monkeypatch):
    from plugins import rgbd_odometry_runtime as runtime

    monkeypatch.setattr(runtime, "cuda_available", lambda: True)
    f2m = runtime.estimator_parameters({"frame_id": "cam_opt"}, "seg0")
    assert f2m["GFTT/Gpu"] == "true"
    assert f2m["ORB/Gpu"] == "true"
    assert f2m["FAST/Gpu"] == "true"
    assert f2m["Vis/CorNNType"] == "4"
    assert "Vis/CorFlowGpu" not in f2m

    flow = runtime.estimator_parameters(
        {"frame_id": "cam_opt", "visual_frontend": "f2f_optical_flow"}, "seg1"
    )
    assert flow["GFTT/Gpu"] == "true"
    assert flow["Vis/CorFlowGpu"] == "true"
    assert "Vis/CorNNType" not in flow

    monkeypatch.setattr(runtime, "cuda_available", lambda: False)
    cpu_f2m = runtime.estimator_parameters({"frame_id": "cam_opt"}, "seg2")
    assert "GFTT/Gpu" not in cpu_f2m
    assert "Vis/CorNNType" not in cpu_f2m


def test_mapping_parameters_enable_cuda_for_rgb_when_available(monkeypatch, tmp_path):
    from plugins import pointcloud_slam_rtabmap as rtabmap

    base = {
        "max_pending": 4,
        "voxel_size_m": 0.05,
        "max_working_nodes": 50,
        "max_update_ms": 200,
    }
    monkeypatch.setattr(rtabmap, "cuda_available", lambda: True)
    rgb_params = rtabmap.mapping_parameters(
        tmp_path / "map.db", "/slam/s0", dict(base, rgb_input="/cam/rgb")
    )
    assert rgb_params["GFTT/Gpu"] == "true"
    assert rgb_params["ORB/Gpu"] == "true"
    assert rgb_params["FAST/Gpu"] == "true"
    assert rgb_params["Kp/NNStrategy"] == "4"
    assert rgb_params["Vis/CorNNType"] == "4"

    scan_only = rtabmap.mapping_parameters(tmp_path / "map.db", "/slam/s1", base)
    assert "GFTT/Gpu" not in scan_only

    monkeypatch.setattr(rtabmap, "cuda_available", lambda: False)
    cpu_rgb = rtabmap.mapping_parameters(
        tmp_path / "map.db", "/slam/s2", dict(base, rgb_input="/cam/rgb")
    )
    assert "GFTT/Gpu" not in cpu_rgb
