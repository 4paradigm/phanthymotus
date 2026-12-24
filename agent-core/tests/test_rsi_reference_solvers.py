"""Cross-version regressions for the TRON2 reference grasp solver."""
import math
import runpy
from pathlib import Path

import pytest


GRASP = Path(__file__).resolve().parents[1] / "src/rsi/reference_solvers/tron2_bottle_grasp"
V6 = runpy.run_path(str(GRASP / "v6/solver.py"))["solve"]
V7 = runpy.run_path(str(GRASP / "v7/solver.py"))["solve"]


def fallen(x, y, yaw):
    return dict(pose_type="fallen", bottle_yaw_rad=yaw, target_pose=[x, y, -.440+.031],
                bottle_radius_m=.031, bottle_height_m=.178, table_z_m=-.440,
                upper_z_m=-.158, overhang_bottom_z_m=-.185, overhang_x_m=.563,
                place_pose=[.675, .105, -.158+.089],
                q_start=[.12, .25, 0., -2.35, 0., -.45, 0.] + [.10]*9)


@pytest.mark.parametrize("x, y, reach", [
    (.658, -.020, .688), (.658, 0., .694), (.695, .020, .699), (.695, .100, .703),
])
def test_gap_hook_uses_first_reachable_depth_for_the_whole_path(x, y, reach):
    data = fallen(x, y, 0.)
    path = V7(data)["extract_plan"]
    assert path[1]["center"] == pytest.approx([reach, y, -.440+.095])
    assert path[2]["center"] == pytest.approx([reach, y, -.440+.042])
    assert path[-1]["q_waypoints"][-1] == data["q_start"]


def test_gap_hook_never_retries_in_front_of_the_detected_center():
    with pytest.raises(ValueError, match="Unreachable extraction pose"):
        V7(fallen(.695, -.02, 0.))


@pytest.mark.parametrize("x, y, yaw, hook_y", [
    (.658, .055, 0., .055), (.658, .055, math.pi/2, .080), (.658, .055, -math.pi/2, .080),
    (.620, .055, math.pi/2, .055), (.658, .090, math.pi/2, .090),
])
def test_hook_shift_is_only_for_deep_sideways_bottles(x, y, yaw, hook_y):
    path = V7(fallen(x, y, yaw))["extract_plan"]
    for step in path[:3]:
        assert step["center"][1] == pytest.approx(hook_y)


@pytest.mark.parametrize("degrees", range(0, 180, 30))
def test_open_zone_stand_up_is_identical_to_v6(degrees):
    data = fallen(.40, .10, math.radians(degrees))
    assert V7(data) == V6(data)


def test_upright_transfer_and_return_are_identical_to_v6():
    data = fallen(.40, .10, 0.)
    data.update(pose_type="upright", target_pose=[.40, .10, -.440+.089])
    del data["bottle_yaw_rad"]
    assert V7(data) == V6(data)
