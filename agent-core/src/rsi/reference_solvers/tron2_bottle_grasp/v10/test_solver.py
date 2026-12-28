"""Standalone offline bundle tests. No dependency on the driver, ROS or a robot."""
import json
import math

import numpy as np
import pytest

from solver import _fk, _HI, _LO, solve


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
    assert plan[3]["center"][2] - plan[1]["center"][2] == pytest.approx(.035)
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
        release = .026 if path is plan else .016
        assert path[7]["center"] == pytest.approx([*dest[:2], dest[2]+release])
        assert not any("q_waypoints" in step for step in path)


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
    {"arm": "right"}, {"overhang_bottom_z_m": -.21}, {"overhang_x_m": .63},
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
    assert result["plan"][7]["center"][2] == pytest.approx(-.158+.19/2+.026)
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
            offset = -.050 if result["mode"] == "extract" else -.041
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
    assert path[7]["center"] == pytest.approx([.64, .105, -.158+.095+.026])


@pytest.mark.parametrize("x, engage, beta", [
    (.45, .565, 20), (.523, .638, 20), (.540, .655, 20), (.541, .656, 18), (.560, .665, 18),
    (.58, .665, 18), (.590, .665, 18), (.61, .684, 18), (.64, .684, 18), (.67, .684, 18), (.68, .684, 18),
])
def test_extract_only(x, engage, beta):
    data = fallen(x, -30)
    result = solve(data)
    assert result["mode"] == "extract" and "plan" not in result and "reverse" not in result
    path = result["extract_plan"]
    assert [s["action"] for s in path] == [
        "extract_entry", "extract_reach", "extract_engage", "extract_pull", "extract_clear", "home"]
    check_path(data, result, path)
    assert [len(s["via_waypoints"]) for s in path] == [2, 2, 2, 2, 1, 2]
    # Without an explicit overhang the solver uses the default -.191 m lip.
    hi = -.44+.115 if x <= .590 else -.191-.180
    assert path[1]["center"] == pytest.approx([engage, .10, hi])
    assert path[1]["via_waypoints"][-1][3] <= -.175
    assert path[2]["center"] == pytest.approx([engage, .10, -.191-.222])
    tcp, rot, *_ = _fk(np.array(path[2]["via_waypoints"][0]))
    mid_z, pitch = (-.391, 5.) if x <= .590 else (-.393, 10.5)
    assert tcp[2] - .050*rot[2, 2] == pytest.approx(mid_z, abs=.0002)
    assert rot[2, 2] == pytest.approx(math.sin(math.radians(pitch)), abs=.002)
    mid, _ = path[3]["via_waypoints"]
    tcp, rot, *_ = _fk(np.array(mid))
    assert tcp - .050*rot[:, 2] == pytest.approx([(engage+.435)/2, .10, -.191-.220], abs=.0002)
    assert path[3]["center"] == pytest.approx([.435, .10, -.191-.222])
    assert path[4]["center"] == pytest.approx([.435, .10, -.191-.170])
    for step, degrees in zip(path, (3, 3, beta, beta, 3)):
        _, rotation, *_ = _fk(np.array(step["q_waypoints"][-1]))
        assert rotation[2, 2] == pytest.approx(math.sin(math.radians(degrees)), abs=.002)


def test_backoff_cannot_pass_eight_mm_in_front_of_the_center():
    with pytest.raises(ValueError, match="Unreachable extraction pose"):
        solve(fallen(.70, -30))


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
