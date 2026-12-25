"""Extended offline geometry checks, separate from the native three-file snapshot."""
import importlib.util
import math
from pathlib import Path

import numpy as np
import pytest


_spec = importlib.util.spec_from_file_location("grasp_v11", Path(__file__).parents[1] / "solver.py")
solver = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(solver)


def scene(x, degrees, y=.10):
    return dict(target_pose=[x, y, -.41], place_pose=[.63, .20, -.158+.11],
                bottle_radius_m=.03, bottle_height_m=.22, table_z_m=-.44, upper_z_m=-.158,
                pose_type="fallen", bottle_yaw_rad=math.radians(degrees),
                q_start=[.12, .25, 0., -2.35, 0., -.45, 0.] + [.10]*9)


def center(q, offset=-.041):
    tcp, rot, *_ = solver._fk(np.array(q))
    return tcp + offset*rot[:, 2], rot


@pytest.mark.parametrize("degrees", range(0, 180, 30))
@pytest.mark.parametrize("x", [.40, .42])
def test_vertical_lift_and_reorientation(x, degrees):
    data = scene(x, degrees)
    path = solver.solve(data)["plan"]
    ingress = path[0]["via_waypoints"]
    assert ingress[0][:7] == [.50, .65, 0., -2.05, 0., -.25, 0.]
    assert ingress[1] == path[4]["q_waypoints"][-1]
    assert center(ingress[1])[0] == pytest.approx([.395, .12, -.23], abs=.0002)
    assert center(ingress[2])[0] == pytest.approx([x, .10, -.41+.080], abs=.0002)
    previous_z = -.41
    for q in path[3]["q_waypoints"]:
        p, rot = center(q)
        assert p[:2] == pytest.approx([x, .10], abs=.0002)
        assert p[2] > previous_z
        previous_z = p[2]
        assert rot[:, 2] == pytest.approx([0, 0, 1], abs=.002)
    assert previous_z == pytest.approx(-.41+.04535, abs=.0002)
    inside, hover, place, retreat = (center(path[i]["q_waypoints"][-1]) for i in (5, 6, 7, 9))
    assert inside[0] == pytest.approx([.395, .12, .012], abs=.00003)
    assert hover[0] == pytest.approx([.63, .20, .012], abs=.00003)
    assert place[0] == pytest.approx([.63, .20, -.022], abs=.00003)
    for (_, rot), yaw in [(inside, -1.15), (hover, -.90), (place, -.90), (retreat, -.90)]:
        assert rot[:, 0] == pytest.approx([0, 0, 1], abs=.0001)
        assert rot[:, 2] == pytest.approx([-math.cos(yaw), -math.sin(yaw), 0], abs=.0001)
    assert retreat[0] - place[0] == pytest.approx(.07*place[1][:, 2], abs=.00005)
    egress = path[-1]["via_waypoints"]
    assert egress[0] == path[5]["q_waypoints"][-1]
    assert egress[1][:7] == [1.15, .25, 0., -2.15, 0., -.45, 0.]
    assert egress[2] == data["q_start"]


def measured_scene(x, y, degrees, table=-.440):
    data = scene(x, degrees, y)
    data.update(target_pose=[x, y, table+.031], place_pose=[.675, .105, -.163+.089],
                table_z_m=table, upper_z_m=-.163, overhang_bottom_z_m=-.185,
                bottle_radius_m=.031, bottle_height_m=.178)
    return data


def check_waypoints(path, home):
    previous = home
    for step in path:
        if step["action"] in ("verify_grasp", "release"):
            continue
        rows, via = step["q_waypoints"], step["via_waypoints"]
        assert rows[0] == previous and 2 <= len(rows) <= 64
        assert 1 <= len(via) <= 3 and via[-1] == rows[-1]
        remaining = iter(rows[1:])
        assert all(q in remaining for q in via)
        assert np.max(np.abs(np.diff(rows, axis=0))) <= .080001
        assert all(q[7:] == home[7:] for q in rows)
        previous = rows[-1]
    assert previous == home


@pytest.mark.parametrize("degrees", range(0, 180, 30))
@pytest.mark.parametrize("x, y", [(.36, .20), (.38, .02), (.40, .14), (.42, .08), (.43, .20)])
def test_open_zone_fold_and_motion_limits(x, y, degrees):
    data = measured_scene(x, y, degrees)
    path = solver.solve(data)["plan"]
    assert path[0]["via_waypoints"][0][:7] == [.50, .65, 0., -2.05, 0., -.25, 0.]
    check_waypoints(path, data["q_start"])


def sampled_gap(q, data):
    # Independent 1 mm axial samples, including the finger/housing radius change.
    tcp, rot, *_ = solver._fk(q)
    phi = data["bottle_yaw_rad"]
    axis = np.array([math.cos(phi), math.sin(phi), 0.])
    zg = np.arange(-50, 221) / 1000
    points = tcp + zg[:, None]*rot[:, 2] - data["target_pose"]
    closest = np.clip(points @ axis, -.058, .058)[:, None]*axis
    return np.min(np.linalg.norm(points - closest, axis=1) - .031 - np.where(zg < .020, .018, .033))


@pytest.mark.parametrize("degrees", range(0, 180, 30))
@pytest.mark.parametrize("y", [.02, .08, .124, .18])
@pytest.mark.parametrize("x", [.44, .49, .542, .585, .60])
def test_flank_sweep(x, y, degrees):
    data = measured_scene(x, y, degrees)
    path = solver.solve(data)["extract_plan"]
    check_waypoints(path, data["q_start"])
    assert [len(step["via_waypoints"]) for step in path] == [2, 2, 1, 3, 1, 2]
    entry, reach, engage, pull, clear, _ = path
    xe, yf, _ = engage["center"]
    assert xe >= x+.030 and xe in [min(x+dx, .655) for dx in (.080, .065, .095, .050)]
    dy_b = abs(math.sin(data["bottle_yaw_rad"]))*.089 + .031
    assert -.015 <= yf <= .295 and abs(yf-y) >= dy_b+.020
    assert reach["center"] == pytest.approx([xe, yf, -.371])
    assert engage["center"] == pytest.approx([xe, yf, -.407])
    start, end = reach["via_waypoints"][-1], engage["via_waypoints"][-1]
    assert max(start[3], end[3]) <= -.175
    for q in np.linspace(start, end, 21):
        assert sampled_gap(q, data) >= .015

    xh = min(x+.030, xe-.015)
    yh = min(max(y + math.copysign(.025, yf-y), -.01), .24)
    hook, mid, out = pull["via_waypoints"]
    assert center(hook, -.050)[0] == pytest.approx([xh, yh, -.407], abs=.0002)
    assert center(mid, -.050)[0] == pytest.approx([(xh+.395)/2, (yh+.10)/2, -.405], abs=.0002)
    assert center(out, -.050)[0] == pytest.approx([.395, .10, -.405], abs=.0002)
    assert clear["center"] == pytest.approx([.395, .10, -.355])
    for step, pitch in zip(path, (5, 5, 18, 18, 5)):
        for q in step["via_waypoints"]:
            if q == entry["via_waypoints"][0]:  # Folded posture, not a Cartesian target.
                continue
            assert center(q)[1][2, 2] == pytest.approx(math.sin(math.radians(pitch)), abs=.002)


def test_rejects_flanks_that_only_clear_a_smaller_bottle():
    data = measured_scene(.61, .18, 90)
    assert solver.solve(data)["extract_plan"][2]["center"][1] == pytest.approx(.018)
    data.update(bottle_radius_m=.036, bottle_height_m=.245, target_pose=[.61, .18, -.404],
                place_pose=[.675, .105, -.163+.245/2])
    path = solver.solve(data)["extract_plan"]
    assert [len(step["via_waypoints"]) for step in path] == [2, 2, 2, 2, 1, 2]
    assert path[2]["center"][1] == .18


def test_retries_whole_candidate_on_waypoint_overflow(monkeypatch):
    original = solver._waypoints
    rejected = []

    def limited(rows, home):
        if len(rows) == 4 and not rejected:
            rejected.append(rows[0])
            return original([rows[0]] * 65, home)
        return original(rows, home)

    monkeypatch.setattr(solver, "_waypoints", limited)
    data = measured_scene(.49, .08, 90)
    path = solver.solve(data)["extract_plan"]
    assert rejected and path[2]["center"][0] == pytest.approx(.49+.065)
    check_waypoints(path, data["q_start"])


def test_bundle_files_are_readable():
    root = Path(__file__).parents[1]
    for path in (root / "manifest.json", root / "solver.py", root / "test_solver.py", Path(__file__)):
        assert path.stat().st_mode & 0o777 == 0o644


def test_unreachable_high_reach_never_falls_back_to_a_low_sweep():
    with pytest.raises(ValueError, match="Unreachable extraction pose"):
        solver.solve(scene(.70, 112, y=-.02))


@pytest.mark.parametrize("x", [.35, .43, .55])
def test_optional_home_and_missing_yaw(x):
    data = scene(x, -210)
    del data["q_start"]
    result = solver.solve(data)
    assert result["bottle_yaw_rad"] == data["bottle_yaw_rad"]
    key = "plan" if x <= .430 else "extract_plan"
    assert all("q_waypoints" not in step and "via_waypoints" not in step for step in result[key])
    del data["bottle_yaw_rad"]
    with pytest.raises(ValueError):
        solver.solve(data)


def test_reproducible_branch_and_invalid_home():
    data = scene(.42, 90)
    assert solver.solve(data) == solver.solve(data)
    data["q_start"][5] = -.75
    with pytest.raises(ValueError, match="reserve"):
        solver.solve(data)
