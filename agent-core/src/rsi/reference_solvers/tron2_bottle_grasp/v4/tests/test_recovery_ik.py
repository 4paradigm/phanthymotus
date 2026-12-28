"""Extended offline geometry checks, separate from the native three-file snapshot."""
import importlib.util
import math
from pathlib import Path

import numpy as np
import pytest


_spec = importlib.util.spec_from_file_location("grasp_v4", Path(__file__).parents[1] / "solver.py")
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
    assert ingress[0][:7] == [.75, .55, 0., -1.95, 0., -.25, 0.]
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


@pytest.mark.parametrize("x, y, reach, hi, lo, stop", [
    (.43001, -.02, .47501, .080, .040, .450), (.55, .24, .595, .080, .040, .450),
    (.640, .10, .685, .080, .040, .450), (.645, .16, .650, .064, .042, .415),
    (.700, .10, .696, .064, .042, .415),
])
def test_extraction_tip_path(x, y, reach, hi, lo, stop):
    path = solver.solve(scene(x, 360, y))["extract_plan"]
    via = [q for step in path for q in step["via_waypoints"]]
    assert via[0] == via[-2]
    assert via[0][:7] == [1.15, .25, 0., -2.15, 0., -.45, 0.]
    expected = [[.415, y, hi], [reach, y, hi], [reach, y, lo],
                [(reach+stop)/2, (y+.10)/2, lo], [stop, .10, lo], [stop, .10, .100]]
    yaw, beta = math.atan2(y-.16758, min(x, .67)), math.radians(10)
    z = [-math.cos(beta)*math.cos(yaw), -math.cos(beta)*math.sin(yaw), math.sin(beta)]
    assert len(via[1:-2]) == len(expected)
    for q, p in zip(via[1:-2], expected):
        tip, rot = center(q, -.055)
        assert tip == pytest.approx(np.array(p)-[0, 0, .44], abs=.00003)
        assert rot[:, 2] == pytest.approx(z, abs=.0001)
        assert rot[2, 0] == pytest.approx(math.cos(beta), abs=.0001)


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
