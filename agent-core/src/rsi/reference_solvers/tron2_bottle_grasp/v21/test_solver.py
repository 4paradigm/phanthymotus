"""Standalone offline bundle tests. No dependency on the driver, ROS or a robot."""
import json
import math

import numpy as np
import pytest

if __package__:
    from .solver import _fk, _HI, _LO, _MIRROR_SIGNS, solve
else:  # Standalone three-file solver bundle.
    from solver import _fk, _HI, _LO, _MIRROR_SIGNS, solve


def args(h=.19, x=.58, r=.032, slot=(.64, .105)):
    return {"target_pose": [x, .10, -.44+h/2], "place_pose": [*slot, -.175+h/2],
            "bottle_height_m": h, "bottle_radius_m": r}


@pytest.mark.parametrize("data", [args(.155, .61, .026), args(), args(.2315, .40), args(.245, .48, .036)])
def test_corridor(data):
    result = solve(data)
    json.dumps(result, allow_nan=False)
    assert result["contactable_object"]["center"] == data["target_pose"]
    assert result["held_object"] == {
        "arm": "left", "shape": "cylinder", "radius": data["bottle_radius_m"],
        "half_length": data["bottle_height_m"]/2, "offset_in_tcp": [0, 0, -.041], "axis_in_tcp": [1, 0, 0],
    }
    low, high = data["target_pose"], data["place_pose"]
    plan, reverse = result["plan"], result["reverse"]
    assert [s["action"] for s in plan[3:7]] == [
        "lift_under_overhang", "pull_out_clear", "lift_above_counter", "cross_to_place"]
    assert [s["action"] for s in reverse[3:7]] == [
        "lift_above_counter", "pull_out_clear", "lower_clear", "push_under_overhang"]
    lift = .057 if data["bottle_height_m"] < .19 else .03535
    assert plan[3]["center"][2] - low[2] == pytest.approx(lift)
    if low[0]+data["bottle_radius_m"] >= .560:
        assert plan[3]["center"][2]+data["bottle_height_m"]/2 < -.191
    assert plan[4]["center"][0] <= .42
    assert plan[5]["center"][2] == pytest.approx(high[2]+.060)
    for i in range(3, 7):
        assert plan[i]["center"] == reverse[9-i]["center"]
    for path, origin, dest in [(plan, low, high), (reverse, high, low)]:
        assert [s["action"] for s in path[:3]] == ["pre_grasp", "grasp", "verify_grasp"]
        assert [s["action"] for s in path[7:]] == ["lower_place", "release", "retreat", "home"]
        assert path[1]["center"] == pytest.approx([*origin[:2], origin[2]+.00035])
        release = .030 if path is plan else .016
        assert path[7]["center"] == pytest.approx([*dest[:2], dest[2]+release])
        assert not any("q_waypoints" in step for step in path)


@pytest.mark.parametrize("arm, sign", [("left", 1), ("right", -1)])
@pytest.mark.parametrize("surface", ["upper", "low"])
def test_180mm_upright_uses_raised_pull_on_both_surfaces(arm, sign, surface):
    slot = [.63, sign*.08, -.163+.09] if surface == "upper" else [.58, sign*.20, -.44+.09]
    result = solve(dict(arm=arm, place_surface=surface, place_pose=slot, q_start=[0.]*16,
                        target_pose=[.6565, sign*.0879, -.44+.09], bottle_height_m=.180,
                        bottle_radius_m=.031321433258480746, table_z_m=-.440, upper_z_m=-.163,
                        overhang_bottom_z_m=-.185, overhang_x_m=.563))
    assert result["arm"] == arm
    assert result["plan"][7]["center"] == pytest.approx([*slot[:2], slot[2]+.030])
    for step in result["plan"][3:5]:
        assert step["center"][2] == pytest.approx(-.44+.09+.057)
        assert -.185 - (step["center"][2]+.09) == pytest.approx(.018)

    # Measured neighbor return in the left-arm frame. Check the dispatched
    # joint chords, not just the Cartesian centers used by perception.
    point = np.array([.62279, .05629, -.39357])
    pull = result["plan"][4]
    targets = [pull["q_waypoints"][0], *pull["via_waypoints"]]
    for a, b in zip(targets, targets[1:]):
        for q in np.linspace(a, b, 31):
            joints = q[:7] if arm == "left" else q[7:14] * _MIRROR_SIGNS
            tcp, rot, *_ = _fk(joints)
            delta = rot.T @ (point-tcp) - result["held_object"]["offset_in_tcp"]
            radial = max(0., math.hypot(*delta[1:]) - result["bottle_radius_m"])
            assert math.hypot(radial, max(0., abs(delta[0]) - .09)) >= .010


@pytest.mark.parametrize("slot", [(.63, .20), (.64, .105), (.64, .01), (.63, -.08)])
def test_empty_arm_folds_behind_table_in_both_directions(slot):
    result = solve(dict(args(.18, .61, .03, slot), q_start=[0.]*16))
    for steps, counts in [(result["plan"], (2, 3)), (result["reverse"], (3, 2))]:
        for stage, count in zip((steps[0], steps[-1]), counts):
            via = stage["via_waypoints"]
            assert len(via) == count and via[-1] == stage["q_waypoints"][-1]
            assert any(q[0] > 1.1 and q[3] < -2 for q in via)
            assert all(q in stage["q_waypoints"] for q in via)
            if count == 3:
                bridge = steps[5 if steps is result["plan"] else 4]["q_waypoints"][-1]
                assert bridge in via
            assert len(stage["q_waypoints"]) <= 64
        for step in steps[1:-1]:
            if step["action"] in ("lift_above_counter", "lower_clear"):
                mid, end = step["via_waypoints"]
                assert mid in step["q_waypoints"][1:-1] and end == step["q_waypoints"][-1]
            elif steps is result["plan"] and step["action"] in ("grasp", "pull_out_clear"):
                via = step["via_waypoints"]
                assert len(via) == 3 and via[-1] == step["q_waypoints"][-1]
                assert all(q in step["q_waypoints"] for q in via)
            else:
                assert "via_waypoints" not in step


def test_calibrated_tcp():
    p, rot, *_ = _fk(np.zeros(7))
    assert p == pytest.approx([-.00044, .16758, -.75689])
    np.testing.assert_allclose(rot, np.eye(3))
    p, rot, *_ = _fk(np.array([.5, .2, -.3, -1.2, .4, .25, -.5]))
    assert p == pytest.approx([.03786545, .04108235, -.59346860], abs=1e-8)
    assert rot[:, 0] == pytest.approx([.93023453, .01043038, .36681729], abs=1e-8)


@pytest.mark.parametrize("data", [args(.155, .62, slot=(.63, .20)), args(),
                                  args(.2315, .40, slot=(.64, .01)), args(.245, .45, slot=(.63, -.08))])
def test_joint_paths(data):
    start = [.12, .25, 0., -2.35, 0., -.45, 0.] + [.10]*9
    result = solve(dict(data, q_start=start))
    json.dumps(result, allow_nan=False)
    for key in ("plan", "reverse"):
        previous = start
        for step in result[key]:
            if step["action"] in ("verify_grasp", "release"):
                assert not step.get("q_waypoints")
                continue
            rows = step["q_waypoints"]
            assert rows[0] == previous and 2 <= len(rows) <= 64
            assert all(row[7:] == start[7:] for row in rows)
            qs = np.array(rows)
            assert np.all(qs >= _LO) and np.all(qs <= _HI)
            assert np.all(qs[:, :7] >= _LO[:7] + .04) and np.all(qs[:, :7] <= _HI[:7] - .04)
            assert np.max(abs(np.diff(qs, axis=0))) <= .080001
            previous = rows[-1]
            if step["action"] == "home":
                continue
            p, rot, *_ = _fk(qs[-1])
            assert p == pytest.approx(step["pose"], abs=.00003)
            assert rot[:, 0] == pytest.approx([0., 0., 1.], abs=.0001)
            if step["action"] not in ("pre_grasp", "retreat"):
                assert p + rot @ result["held_object"]["offset_in_tcp"] == pytest.approx(step["center"], abs=.00003)
        assert previous == start


@pytest.mark.parametrize("bad", [
    args(.21), args(.245), args(.204), args(.2315, .525), args(.154), args(.246), args(r=.037),
    {"arm": "auto"}, {"overhang_bottom_z_m": -.21}, {"overhang_x_m": .63},
    {"place_pose": [.64, .10, -.10]}, {"target_pose": [.4, True, -.345]},
    {"target_pose": [.4, float("nan"), -.345]}, {"q_start": [0]*15}, {"q_start": [0]*15+[2.]},
    {"q_start": [0]*7+[float("inf")]+[0]*8}, {"q_start": None},
    {"q_start": [0]*5+[_HI[5].item()]+[0]*10}, {"q_start": [0]*5+[-.75]+[0]*10},
    {"upper_z_m": .8, "place_pose": [.64, .105, .895]},
    dict(args(.155), target_pose=[.66, -.05, -.44+.155/2]),
])
def test_reject(bad):
    with pytest.raises(ValueError):
        solve({**args(), **bad})


def test_upright_default_and_reverse_at_calibrated_counter():
    data = dict(args(), upper_z_m=-.158, place_pose=[.64, .105, -.158+.19/2], q_start=[0.]*16)
    result = solve(data)
    assert result == solve(dict(data, pose_type="upright"))
    assert result["plan"][7]["center"][2] == pytest.approx(-.158+.19/2+.030)
    assert result["reverse"][1]["center"][2] == pytest.approx(-.158+.19/2+.00035)
    assert result["reverse"][7]["center"][2] == pytest.approx(-.44+.19/2+.016)


def fallen(x, degrees):
    return dict(args(), pose_type="fallen", bottle_yaw_rad=math.radians(degrees),
                target_pose=[x, .10, -.44+.032], upper_z_m=-.158,
                place_pose=[.64, .105, -.158+.19/2], q_start=[0.]*14+[.1, -.2])


def check_path(data, result, steps):
    json.dumps(result, allow_nan=False)
    for key in ("target_pose", "place_pose", "pose_type", "bottle_yaw_rad", "bottle_radius_m", "bottle_height_m"):
        assert result[key] == data[key]
    home = previous = data["q_start"]
    for step in steps:
        if step["action"] in ("verify_grasp", "release"):
            assert set(step) == {"action"}
            continue
        rows, via = step["q_waypoints"], step["via_waypoints"]
        assert rows[0] == previous and 2 <= len(rows) <= 64
        assert 1 <= len(via) <= 3 and via[-1] == rows[-1]
        remaining = iter(rows[1:])
        assert all(q in remaining for q in via)
        assert all(q[7:] == home[7:] for q in rows)
        qs = np.array(rows)
        assert np.all(qs[:, :7] >= _LO[:7]+.04) and np.all(qs[:, :7] <= _HI[:7]-.04)
        assert np.max(abs(np.diff(qs, axis=0))) <= .080001
        previous = rows[-1]
        if step["action"] != "home":
            tcp, rot, *_ = _fk(qs[-1])
            top = step["action"] in ("pre_grasp", "grasp", "lift_under_overhang", "pull_out_clear")
            rake = result["mode"] == "extract" and result.get("extract_strategy", "rake") == "rake"
            offset = -.050 if rake else -.041
            # The IK tolerance applies to the bottle center, not the offset TCP origin.
            contact = top or result["mode"] == "extract"
            assert tcp == pytest.approx(step["pose"], abs=.0002 + abs(offset)*.002 if contact else .00003)
            assert np.linalg.norm(tcp + rot[:, 2]*offset - step["center"]) < (.0002 if contact else .00003)
    assert previous == home


@pytest.mark.parametrize("degrees", range(0, 180, 30))
def test_top_grasp(degrees):
    data = fallen(.41, degrees)
    data["q_start"][:7] = [.12, .25, 0., -2.35, 0., -.45, 0.]
    result = solve(data)
    assert result["mode"] == "transfer" and "reverse" not in result
    path = result["plan"]
    assert [s["action"] for s in path] == [
        "pre_grasp", "grasp", "verify_grasp", "lift_under_overhang", "pull_out_clear",
        "lift_above_counter", "cross_to_place", "lower_place", "release", "retreat", "home"]
    check_path(data, result, path)
    assert path[0]["via_waypoints"][0][:7] == [.50, .65, 0., -2.05, 0., -.25, 0.]
    phi = data["bottle_yaw_rad"]
    c, s = math.cos(phi), math.sin(phi)
    assert result["contactable_object"]["center"] == data["target_pose"]
    assert result["contactable_object"]["half_extents_or_radius_height"] == [
        round(abs(c)*.095 + abs(s)*.032, 5), round(abs(s)*.095 + abs(c)*.032, 5), .032]
    assert result["held_object"] == {
        "arm": "left", "shape": "cylinder", "radius": .032, "half_length": .095,
        "offset_in_tcp": [0, 0, -.041], "axis_in_tcp": [1, 0, 0]}
    _, rot, *_ = _fk(np.array(path[1]["q_waypoints"][-1]))
    assert abs(rot[:, 0] @ [c, s, 0]) == pytest.approx(1.)
    assert rot[:, 2] == pytest.approx([0, 0, 1], abs=.002)
    assert path[1]["q_waypoints"][-1][1] <= 1.6 and path[4]["q_waypoints"][-1][1] <= 1.6
    assert path[1]["center"] == pytest.approx([.41, .10, -.408+.00035])
    assert path[3]["center"] == pytest.approx([.41, .10, -.408+.04535])
    assert path[7]["center"] == pytest.approx([.64, .105, -.158+.095+.030])


def test_live_bottle_3_respects_coupled_wrist_through_pull_and_return():
    data = fallen(.4217, 0)
    data.update(bottle_yaw_rad=.9726, target_pose=[.4217, .0482, -.409],
                bottle_radius_m=.031, bottle_height_m=.178, place_pose=[.675, .105, -.163+.089],
                upper_z_m=-.163, overhang_bottom_z_m=-.185)
    result = solve(data)
    check_path(data, result, result["plan"])
    for step in result["plan"]:
        for key in ("q_waypoints", "via_waypoints"):
            assert all(abs(q[5]) + abs(q[6]) <= 1.45 for q in step.get(key, []))


@pytest.mark.parametrize("slot", [(.665, .200), (.675, .105), (.675, .010), (.665, -.080)])
def test_lower_place_reserves_clearance_for_loaded_arm_sag(slot):
    data = dict(fallen(.4206, 0), target_pose=[.4206, .0477, -.409], bottle_yaw_rad=1.0022,
                bottle_radius_m=.031, bottle_height_m=.178, upper_z_m=-.163,
                overhang_bottom_z_m=-.185, place_pose=[*slot, -.163+.089])
    # Use the actual DACH_TRON2A_379 Home for the extended S0 return.
    data["q_start"] = [-.6843, 1.0382, -1.0475, -1.0402, .526085, -.5214, -.5249,
                       -.6919, -1.038, 1.0546, -1.0505, -.5177, -.5199, .5189, -.783827, 0.]
    result = solve(data)
    lower = next(step for step in result["plan"] if step["action"] == "lower_place")
    assert result["place_pose"] == data["place_pose"]
    assert lower["center"] == pytest.approx([*slot, data["upper_z_m"] + .089 + .030])
    tcp, rot, *_ = _fk(np.array(lower["q_waypoints"][-1]))
    bottom = (tcp + rot @ result["held_object"]["offset_in_tcp"])[2] - .089
    # Allow 11 mm of downward sag and the guard's 15 mm marble margin.
    assert bottom - .011 - data["upper_z_m"] - .015 == pytest.approx(.004, abs=.00003)


@pytest.mark.parametrize("x, mode", [(.4458, "transfer"), (.460, "transfer"), (.460001, "extract"), (.465, "extract")])
def test_direct_recovery_after_episode_8776e980(x, mode):
    data = dict(fallen(x, 0), target_pose=[x, .0163, -.409], bottle_yaw_rad=2.6006,
                bottle_radius_m=.031, bottle_height_m=.178, upper_z_m=-.163,
                overhang_bottom_z_m=-.185, place_pose=[.675, .105, -.163+.089])
    data["q_start"][:7] = [.12, .25, 0., -2.35, 0., -.45, 0.]
    result = solve(data)
    assert result["mode"] == mode
    assert ("extract_plan" in result) == (mode == "extract")
    assert ("plan" in result) == (mode == "transfer")


@pytest.mark.parametrize("x", [.461, .523, .56, .58])
def test_extract_only(x):
    data = fallen(x, -30)
    result = solve(data)
    assert result["mode"] == "extract" and "plan" not in result and "reverse" not in result
    path = result["extract_plan"]
    assert [s["action"] for s in path] == [
        "extract_entry", "extract_reach", "extract_engage", "extract_pull", "extract_clear", "home"]
    check_path(data, result, path)
    assert path[2]["center"][0] <= .690
    assert path[3]["center"][:2] == pytest.approx([.435, .10-.095/2])
    for step in path:
        assert all(abs(q[5]) + abs(q[6]) <= 1.45 for q in step["q_waypoints"])


def test_inverted_hook_on_deep_diagonal_bottle():
    data = dict(fallen(.602, 0), target_pose=[.602, -.0046, -.409], bottle_yaw_rad=1.2198,
                bottle_radius_m=.031, bottle_height_m=.178, upper_z_m=-.163,
                overhang_bottom_z_m=-.185, place_pose=[.665, .20, -.163+.089])
    # Use the actual DACH_TRON2A_379 Home for the extended S0 return.
    data["q_start"] = [-.6843, 1.0382, -1.0475, -1.0402, .526085, -.5214, -.5249,
                       -.6919, -1.038, 1.0546, -1.0505, -.5177, -.5199, .5189, -.783827, 0.]
    result = solve(data)
    path = result["extract_plan"]
    check_path(data, result, path)
    tip, pull = path[2], path[3]
    assert tip["center"][:2] == pytest.approx([.690, .035])
    _, rot, *_ = _fk(np.array(tip["q_waypoints"][-1]))
    assert rot[2, 0] < 0 and rot[2, 2] > .6
    assert pull["center"][:2] == pytest.approx([.435, .035])
    assert max(abs(q[5]) + abs(q[6]) for s in path for q in s["q_waypoints"]) <= 1.45


def test_live_deep_bottle_pinch_returns_home_before_rescan():
    data = dict(fallen(.6171, 0), target_pose=[.6171, .1109, -.409], bottle_yaw_rad=.3934,
                bottle_radius_m=.031, bottle_height_m=.178, upper_z_m=-.163,
                overhang_bottom_z_m=-.185, place_pose=[.665, .20, -.163+.089])
    data["q_start"] = [-.6843, 1.0382, -1.0475, -1.0402, .526085, -.5214, -.5249,
                       -.6919, -1.038, 1.0546, -1.0505, -.5177, -.5199, .5189, -.783827, 0.]
    result = solve(data)
    assert result["mode"] == "extract" and result["extract_strategy"] == "pinch"
    assert "plan" not in result and "reverse" not in result
    steps = result["extract_plan"]
    check_path(data, result, steps)
    assert [s["action"] for s in steps] == [
        "pre_grasp", "grasp", "verify_grasp", "lift_under_overhang", "pull_out_clear",
        "lower_place", "release", "retreat", "home"]
    assert steps[0]["via_waypoints"][0][:7] == [.50, .65, 0., -2.05, 0., -.25, 0.]
    assert steps[1]["center"] == pytest.approx([.6171, .1109, -.40865])
    assert steps[3]["center"] == pytest.approx([.6171, .1109, -.37365])
    assert steps[4]["center"] == pytest.approx([.415, .1109, -.355])
    assert steps[5]["center"] == pytest.approx([.415, .1109, -.381])
    assert result["contactable_object"]["center"] == data["target_pose"]
    held = result["held_object"]
    assert held["offset_in_tcp"] == [0., 0., -.041]
    assert held["shape"] == "cylinder" and held["radius"] == .031 and held["half_length"] == .089
    axis = np.array([math.cos(.3934), math.sin(.3934), 0.])
    _, grasp, *_ = _fk(np.array(steps[1]["q_waypoints"][-1]))
    assert grasp[2, 0] < 0 and grasp[0, 2] < 0
    assert abs(grasp[:, 1] @ axis) < .0001
    assert grasp @ held["axis_in_tcp"] == pytest.approx(axis, abs=.0001)
    assert max(abs(q[5])+abs(q[6]) for step in steps for q in step.get("q_waypoints", [])) <= 1.45
    for step in steps[3:6]:
        for via in step["via_waypoints"]:
            _, rot, *_ = _fk(np.array(via))
            assert abs(rot[2] @ held["axis_in_tcp"]) < .0001
    assert steps[7]["center"] == pytest.approx(np.array(steps[5]["center"]) + .080*rot[:, 2], abs=.00002)


@pytest.mark.parametrize("x", [.640001, .68, .70])
def test_reject_beyond_pinch_workspace(x):
    with pytest.raises(ValueError, match="Unreachable extraction pose"):
        solve(fallen(x, -30))


@pytest.mark.parametrize("bad", [
    {"pose_type": "rolling"}, {"bottle_yaw_rad": None}, {"bottle_yaw_rad": True},
    {"bottle_yaw_rad": math.inf}, {"bottle_yaw_rad": math.nan}, {"bottle_yaw_rad": "0"},
    {"target_pose": [.41, .10, -.408002]}, {"place_pose": [.64, .105, -.063002]},
    {"target_pose": [.349, .10, -.408]}, {"target_pose": [.701, .10, -.408]},
    {"target_pose": [.50, -.021, -.408]}, {"target_pose": [.50, .241, -.408]},
])
def test_reject_fallen(bad):
    with pytest.raises(ValueError):
        solve({**fallen(.41, 0), **bad})
