import math

import pytest

from solver import solve


ARGS = {"arm": "left", "target_pose": [.41, .15, -.32], "place_pose": [.63, .24, .025],
        "bottle_radius_m": .034, "bottle_height_m": .23}


def test_vertical_lift_before_transfer():
    result = solve(dict(ARGS, gripper_obs=.25))
    steps = {s["action"]: s for s in result["plan"]}
    assert result["adaptive_yaw_rad"] == pytest.approx(math.atan2(.15 - .09178, .41))
    assert result["contactable_object"]["half_extents_or_radius_height"] == [.034, .23]
    assert result["held_object"]["offset_in_tcp"] == [0, 0, 0]
    assert steps["lift"]["pose"][:2] == ARGS["target_pose"][:2]
    assert steps["over_lip"]["pose"][2] == steps["lift"]["pose"][2] > ARGS["place_pose"][2] + .05
    assert steps["place"]["pose"] == ARGS["place_pose"]


def test_withdraw_under_curved_lip_before_raising():
    args = dict(ARGS, target_pose=[.56, .24, -.32])
    result = solve(args)
    steps = {s["action"]: s for s in result["plan"]}
    assert list(steps).index("verify_grasp") < list(steps).index("retract_under_lip") < list(steps).index("lift")
    x, y, low = steps["retract_under_lip"]["pose"]
    assert low > -.32 and low + .115 < -.14
    assert math.hypot(x + 1.57, y) + .034 < 2.08
    assert steps["lift"]["pose"][:2] == [x, y]
    assert steps["over_lip"]["pose"][2] - .115 > -.09
    assert result["held_object"]["half_length"] == pytest.approx(args["bottle_height_m"] / 2)
    tall = dict(args, target_pose=[.56, .24, -.28], bottle_height_m=.31)
    with pytest.raises(ValueError, match="no clear vertical path"):
        solve(tall)  # the original place pose would put the base below the counter
    with pytest.raises(ValueError, match="insufficient clearance"):
        solve(dict(tall, place_pose=[.63, .24, .065]))


def test_no_lift_on_empty_grasp():
    result = solve(dict(ARGS, gripper_obs=.24))
    assert result["empty_grasp_detected"] and result["held_object"] is None
    assert result["plan"] == [{"action": "retry_localize_and_grasp"}]
    with pytest.raises(ValueError):
        solve(dict(ARGS, bottle_height_m=-1))
