"""Check calibrated forward and reverse TCP paths without a simulator."""
import math

import pytest

from solver import EDGE, HEIGHT, RADIUS, TABLE, UPPER, solve


def args(x=.4, y=.10):
    return dict(arm="left", target_pose=[x, y, TABLE + HEIGHT/2], place_pose=[.66, .11, UPPER + HEIGHT/2],
                bottle_radius_m=RADIUS, bottle_height_m=HEIGHT)


@pytest.mark.parametrize("x,y", [(.34, .02), (.402, .12), (.47, .14), (.41, .205)])
def test_route(x, y):
    data = args(x, y)
    result = solve(data)
    held = result["held_object"]
    assert held["shape"] == "cylinder" and held["radius"] == .032 and held["half_length"] == .2315/2
    axis = held["axis_in_tcp"]
    assert math.isclose(math.hypot(*axis), 1.)
    dz = sum(a*b for a, b in zip(axis, held["offset_in_tcp"]))
    assert dz == pytest.approx(HEIGHT/2 - .1476)
    assert result["plan"][4]["pose"][0] + .0315 + RADIUS < EDGE
    assert result["reverse"][-1]["action"] == "home"
    for path, target, z in [(result["plan"], data["place_pose"], UPPER),
                            (result["reverse"], data["target_pose"], TABLE)]:
        actions = [step["action"] for step in path]
        order = [actions.index(a) for a in ("approach", "close", "verify_grasp", "lift", "cross",
                                             "place", "release", "retreat")]
        assert order == sorted(order)
        assert path[actions.index("cross")]["pose"][2] - .1476 - RADIUS > UPPER
        px, py, pz = path[actions.index("place")]["pose"]
        assert pz == pytest.approx(z + .1476 - .0015)
        assert [px + .0315*math.cos(result["yaw"]), py - .0315*math.sin(result["yaw"])] == pytest.approx(target[:2])


@pytest.mark.parametrize("bad", [
    dict(arm="right"), dict(bottle_height_m=.3), dict(bottle_radius_m=.06),
    dict(place_pose=[.55, .1, -.02875]), dict(target_pose=[.4, float("nan"), -.32]),
    dict(target_pose=[.60, .1, -.32]), dict(bottle_radius_m=float("nan")),
])
def test_reject(bad):
    with pytest.raises(ValueError):
        solve({**args(), **bad})
