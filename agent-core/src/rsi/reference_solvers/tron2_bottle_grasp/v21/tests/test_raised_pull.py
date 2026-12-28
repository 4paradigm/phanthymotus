"""Extended offline geometry checks, separate from the native three-file snapshot."""
import importlib.util
import math
from pathlib import Path

import numpy as np
import pytest


_spec = importlib.util.spec_from_file_location("grasp_v21", Path(__file__).parents[1] / "solver.py")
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
    assert place[0] == pytest.approx([.63, .20, -.018], abs=.00003)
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
    for step in path:
        for key in ("q_waypoints", "via_waypoints"):
            assert all(abs(q[5]) + abs(q[6]) <= 1.45 for q in step.get(key, []))


def test_top_grasp_rejects_an_unsafe_wrist_branch(monkeypatch):
    relax = solver._relax_wrist

    def unsafe(q, center, target, **kwargs):
        q = relax(q, center, target, **kwargs)
        if center[2] == -.23:  # Pull can violate the coupled bound despite valid joint limits.
            q[5:7] = [.70, -.80]
        return q

    monkeypatch.setattr(solver, "_relax_wrist", unsafe)
    with pytest.raises(ValueError, match="No continuous top-grasp"):
        solver.solve(measured_scene(.42, .06, 60))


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
@pytest.mark.parametrize("y", [.00, .06, .12, .18])
@pytest.mark.parametrize("x", [.465, .50, .54, .58, .61])
def test_primary_hook_and_pinch_fallback(x, y, degrees):
    data = measured_scene(x, y, degrees)
    if (x, y, degrees) == (.61, 0., 30):
        with pytest.raises(ValueError, match="no clear pinch"):
            solver.solve(data)
        return
    result = solver.solve(data)
    path = result["extract_plan"]
    check_waypoints(path, data["q_start"])
    if x == .61 and degrees in (0, 30, 150):
        assert result["extract_strategy"] == "pinch"
        assert path[5]["center"] == pytest.approx([.415, np.clip(y, .04, .16), -.381])
        assert max(abs(q[5])+abs(q[6]) for step in path for q in step.get("q_waypoints", [])) <= 1.45
        return
    assert result.get("extract_strategy", "rake") == "rake"
    hook_x, hook_y, _ = path[2]["center"]
    assert x < hook_x <= .690
    assert max(abs(q[5]) + abs(q[6]) for step in path for q in step["q_waypoints"]) <= 1.45
    for step in path[:3]:
        prev = step["q_waypoints"][0]
        for via in step["via_waypoints"]:
            assert min(sampled_gap(q, data) for q in np.linspace(prev, via, 31)) >= .005
            prev = via
    for q in path[3]["via_waypoints"]:
        tip, _ = center(q, -.050)
        assert tip[0] < hook_x and tip[1] == pytest.approx(hook_y, abs=.0002)
        hook_x = tip[0]
    assert hook_x == pytest.approx(.435, abs=.00005)


def test_live_neighbor_clearance_including_the_fully_open_fingers():
    data = measured_scene(.602, -.0046, math.degrees(1.2198))
    data["q_start"] = [-.6843, 1.0382, -1.0475, -1.0402, .526085, -.5214, -.5249,
                       -.6919, -1.038, 1.0546, -1.0505, -.5177, -.5199, .5189, -.783827, 0.]
    path = solver.solve(data)["extract_plan"]
    neighbor = np.array([.6604, -.0891, -.352])
    for i, step in enumerate(path):
        prev = step["q_waypoints"][0]
        for via in step["via_waypoints"]:
            for q in np.linspace(prev, via, 51):
                if i < 3:
                    assert sampled_gap(q, data) >= .010
                tcp, rot, *_ = solver._fk(q)
                for z in (-.033, .005):
                    p = tcp + z*rot[:, 2] + np.linspace(-.0545, .0545, 31)[:, None]*rot[:, 1]
                    d = p - neighbor
                    d[:, 2] -= np.clip(d[:, 2], -.088, .088)
                    assert np.min(np.linalg.norm(d, axis=1)) - .0345 - .017 >= .015
            prev = via


def test_no_unchecked_fallback_on_clearance_or_waypoint_failure(monkeypatch):
    data = measured_scene(.61, .12, 0)
    for name in ("_hook_clear", "_pinch_carry_clear"):
        with monkeypatch.context() as m:
            m.setattr(solver, name, lambda *args: False)
            with pytest.raises(ValueError, match="no clear pinch"):
                solver.solve(data)
    original = solver._waypoints
    monkeypatch.setattr(solver, "_waypoints", lambda rows, home: original([rows[0]] * 65, home))
    with pytest.raises(ValueError, match="no clear pinch"):
        solver.solve(data)


@pytest.mark.parametrize("table", [-.440, -.450])
def test_pinches_only_after_rear_approach_screen_fails(monkeypatch, table):
    data = measured_scene(.58, .12, 0, table)
    assert solver.solve(data).get("extract_strategy", "rake") == "rake"
    monkeypatch.setattr(solver, "_rim_clear", lambda *args: False)
    assert solver.solve(data)["extract_strategy"] == "pinch"


def test_coupled_wrist_limit_includes_pinch_entry_and_return(monkeypatch):
    def unsafe(q, *args, **kwargs):
        q[5:7] = [.70, -.80]
        return q

    monkeypatch.setattr(solver, "_relax_wrist", unsafe)
    with pytest.raises(ValueError, match="no clear pinch"):
        solver.solve(measured_scene(.61, .12, 0))


def test_bundle_files_are_readable():
    root = Path(__file__).parents[1]
    for path in (root / "manifest.json", root / "solver.py", root / "test_solver.py", Path(__file__)):
        assert path.stat().st_mode & 0o777 == 0o644


def test_unreachable_high_reach_never_falls_back_to_a_low_sweep():
    with pytest.raises(ValueError, match="Unreachable extraction pose"):
        solver.solve(scene(.70, 112, y=-.02))


@pytest.mark.parametrize("x", [.35, .43, .46, .55])
def test_optional_home_and_missing_yaw(x):
    data = scene(x, -210)
    del data["q_start"]
    result = solver.solve(data)
    assert result["bottle_yaw_rad"] == data["bottle_yaw_rad"]
    key = "plan" if x <= .460 else "extract_plan"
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


def test_adaptive_hook_converges_after_the_latch():
    data = measured_scene(.5515, -.0057, 74.9)
    data["hook_y_m"] = .064
    path = solver.solve(data)["extract_plan"]
    check_waypoints(path, data["q_start"])
    assert path[2]["action"] == "extract_engage" and path[2]["center"][1] == .064
    assert path[3]["action"] == "extract_pull"
    latch, mid, stop = (center(q, -.050)[0] for q in path[3]["via_waypoints"])
    z = data["table_z_m"] + data["bottle_radius_m"] + .002
    assert latch == pytest.approx([.620415, .064, z], abs=.00005)
    assert mid == pytest.approx([.527708, (.064+.0293)/2, z], abs=.00005)
    assert stop == pytest.approx([.435, .0293, z], abs=.00005)
    assert max(abs(q[5])+abs(q[6]) for step in path for q in step["q_waypoints"]) <= 1.45


@pytest.mark.parametrize("hook_y", [False, "0.064", math.nan, math.inf, -.021, .241, .20])
def test_invalid_hook_never_falls_back_to_pinch(hook_y):
    with pytest.raises(ValueError):
        solver.solve(dict(measured_scene(.5515, -.0057, 74.9), hook_y_m=hook_y))


@pytest.mark.parametrize("screen", ["_bottle_gap", "_rim_clear", "_hook_clear"])
def test_offset_hook_fails_closed_on_a_clearance_veto(monkeypatch, screen):
    monkeypatch.setattr(solver, screen, lambda *args: 0)
    with pytest.raises(ValueError, match="no clear inverted hook"):
        solver.solve(dict(measured_scene(.5515, -.0057, 74.9), hook_y_m=.064))


@pytest.mark.parametrize("x, y, angle", [(.5515, -.0057, 74.9), (.61, .12, 0), (.41, .08, 60)])
def test_omitted_or_null_hook_uses_the_same_nominal_plan(x, y, angle):
    data = measured_scene(x, y, angle)
    assert solver.solve(data) == solver.solve(dict(data, hook_y_m=None))


@pytest.mark.parametrize("y", [.20, .12, .04, -.04, -.12, -.20])
@pytest.mark.parametrize("fallen", [False, True])
def test_low_row_ends_upright_with_parked_other_arm(y, fallen):
    side = 1 if y > 0 else -1
    arm = "left" if y > 0 else "right"
    data = measured_scene(.435, side*.08, side*75.)
    data["q_start"] = [-.6843, 1.0382, -1.0475, -1.0402, .526085, -.5214, -.5249,
                       -.6919, -1.038, 1.0546, -1.0505, -.5177, -.5199, .5189, -.783827, 0.]
    if not fallen:
        data.update(pose_type="upright", target_pose=[.6565, side*.0879, -.351])
    data.update(arm=arm, place_surface="low", place_pose=[.58, y, -.351])
    result = solver.solve(data)
    assert result["arm"] == result["held_object"]["arm"] == arm
    assert result["place_surface"] == "low" and "reverse" not in result
    path = result["plan"]
    assert [s["action"] for s in path] == [
        "pre_grasp", "grasp", "verify_grasp", "lift_under_overhang", "pull_out_clear",
        "align_slot", "push_under_overhang", "lower_place", "release", "retreat", "home"]
    assert path[7]["center"] == pytest.approx([.58, y, -.351+.030])
    assert path[6]["center"][2] == pytest.approx(-.351 + (.03535 if fallen else .057))
    assert path[7]["center"][2] < path[6]["center"][2]
    home = data["q_start"]
    i = 0 if side == 1 else 7
    last = home
    for step in path:
        if "q_waypoints" not in step:
            continue
        rows = step["q_waypoints"]
        assert rows[0] == last and 2 <= len(rows) <= 64
        assert 1 <= len(step["via_waypoints"]) <= 3 and step["via_waypoints"][-1] == rows[-1]
        for q in rows + step["via_waypoints"]:
            assert q[:i] + q[i+7:] == home[:i] + home[i+7:]
            assert abs(q[i+5]) + abs(q[i+6]) <= 1.45
        last = rows[-1]
    assert last == home
    q = path[7]["q_waypoints"][-1][i:i+7]
    p, rot = center(q if side == 1 else q * solver._MIRROR_SIGNS)
    assert p == pytest.approx([.58, abs(y), -.351+.030], abs=3e-5)
    assert rot[:, 0] == pytest.approx([0, 0, 1], abs=1e-4)


@pytest.mark.parametrize("x, y, deg, hook", [(.5515, -.0057, 74.9, .064), (.6171, .1109, math.degrees(.3934), None),
                                            (.42, .10, 30., None), (.6565, .0879, None, None)])
def test_reflected_right_plan_matches_left_including_home_and_tcp_axis(x, y, deg, hook):
    left = measured_scene(x, y, deg or 0.)
    if deg is None:
        left.update(pose_type="upright", target_pose=[x, y, -.351])
    if hook is not None:
        left["hook_y_m"] = hook
    right = {**left, "arm": "right", "q_start": solver._mirror_joints(left["q_start"])}
    for key in ("place_pose", "target_pose"):
        a, b, c = left[key]
        right[key] = [a, -b, c]
    right["bottle_yaw_rad"] = math.pi - left["bottle_yaw_rad"]
    if hook is not None:
        right["hook_y_m"] = -hook
    a, b = solver.solve(left), solver.solve(right)
    assert b["arm"] == "right" and b["target_pose"] == right["target_pose"] and b["place_pose"] == right["place_pose"]
    reflection = np.array([1., -1., 1.])
    if "held_object" in a:
        assert b["held_object"]["arm"] == "right"
        assert b["contactable_object"]["center"] == right["target_pose"]
        assert b["held_object"]["axis_in_tcp"] == pytest.approx(a["held_object"]["axis_in_tcp"] * reflection)
    if deg is not None:
        assert b["bottle_yaw_rad"] == right["bottle_yaw_rad"]
    for key in ("plan", "reverse", "extract_plan"):
        for p, s in zip(a.get(key, ()), b.get(key, ()), strict=True):
            for name in ("center", "pose"):
                if name in p:
                    assert s[name] == pytest.approx(p[name]*reflection)
            for name in ("q_waypoints", "via_waypoints"):
                if name in p:
                    np.testing.assert_allclose(s[name], [solver._mirror_joints(q) for q in p[name]], atol=1e-7)


def test_inferred_low_surface_and_invalid_row_requests():
    data = dict(measured_scene(.415, .10, 45), place_pose=[.58, .12, -.351])
    del data["q_start"]
    assert solver.solve(data)["place_surface"] == "low"
    for bad in ({"arm": "auto"}, {"place_surface": "upper"}, {"place_surface": "floor"},
                {"place_pose": [.58, -.11, -.351]}, {"place_pose": [.661, .12, -.351]},
                {"place_pose": [.44, .12, -.351]}, {"place_pose": [.58, .12, -.35]},
                {"target_pose": [.58, .12, -.409]}, {"overhang_bottom_z_m": -.23}):
        with pytest.raises(ValueError):
            solver.solve({**data, "place_surface": "low", **bad})
