"""Standalone offline bundle tests. No dependency on the driver, ROS or a robot."""
import json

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
        assert path[7]["center"] == pytest.approx([*dest[:2], dest[2]+.016])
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
        assert not any("via_waypoints" in step for step in steps[1:-1])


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
