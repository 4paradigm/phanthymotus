import math

import numpy as np
import pytest

from plugins.navi import depth, reactive


@pytest.mark.parametrize("side", [-1, 1])
@pytest.mark.parametrize(("angle", "room", "corridor", "blocked"), [
    (.25, 3., False, True), (.52, .70, False, False), (.06, 3., False, False),
    (.25, 3., True, False),
])
def test_side_flank_blocks_only_turns_that_cut_across_it(side, angle, room, corridor, blocked):
    # The side of a long case is outside the straight footprint. The target
    # direction would cut across it. The camera loses the case while alongside.
    state = reactive.Avoidance()
    intrinsics = (160, 105., 79.5)
    vertical = (60, 105., 29.5)
    mount = np.array([[0., 0., 1., 0.], [-1., 0., 0., 0.],
                      [0., -1., 0., .48], [0., 0., 0., 1.]])
    ray = side * (np.arange(160) - 79.5) / 105.
    distance = np.maximum(1.10, .54 / np.maximum(.001, ray))
    visible = (distance <= 2.32) & (distance * ray <= 1.10)
    columns = np.where(visible, distance, 5.)
    if corridor:
        columns = np.minimum(columns, .56 / np.maximum(.001, -ray))
    image = np.broadcast_to(columns, (60, 160))
    outcome = []
    for frame, measured in ((image, (0., 0., 0.)),
                            (np.full_like(image, 5.), (.25, 0., 0.))):
        points = depth.obstacle_columns(frame, .65, intrinsics, body=(mount, vertical))
        points[:, 0] -= .30
        reactive.advance_detour(state, measured, .1, .60)
        outcome.append(reactive.command(
            points, -side * angle, room, state, front=0., rear=.60, half_width=.30,
            margin=.03, speed=.30, yaw_limit=1., braking=.45, hold=.8,
            forward_floor=0., yaw_floor=.04, yaw_gain=1., measured=measured,
            dt=.1, forward_stop=.60, view_tangent=math.tan(.65),
            flank_view=(frame, mount, intrinsics, vertical, None),
        ))
    assert all(vx > 0. for vx, _ in outcome)
    if blocked:
        assert outcome[0][0] == pytest.approx(.30)
    assert (outcome[-1][1] * side >= 0.) == blocked
