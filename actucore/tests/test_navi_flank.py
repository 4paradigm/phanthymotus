import math

import numpy as np
import pytest

from plugins.navi import reactive


def drive(points, state, target_yaw=0.):
    return reactive.command(np.asarray(points), target_yaw, 3., state,
                            front=0., rear=.60, half_width=.30, margin=.03,
                            speed=.3, yaw_limit=1., braking=.45, hold=1.,
                            forward_floor=0., yaw_floor=.04, yaw_gain=1.,
                            measured=(0., 0., 0.), dt=.1, forward_stop=.60)


@pytest.mark.parametrize("side", [-1, 1])
def test_forward_only_view_cannot_clear_a_tight_unobserved_flank_for_return(side):
    state = reactive.Avoidance(side=side, edge=(-1.6, -side * .34), axis=0.,
                               target_heading=-side * .55, obstacle_depth=.85, edge_offset=.43)
    forward_view = [[3., r] for r in np.linspace(-1.5, 1.5, 41)]
    vx, wz = drive(forward_view, state)
    assert state.edge is not None
    assert vx > 0.
    assert wz * side >= 0.


@pytest.mark.parametrize("angle", [-.24, .24])
def test_detour_follows_the_measured_oblique_face_normal(angle):
    r = np.linspace(-.18, .18, 81)
    points = np.column_stack((.92 + math.tan(angle) * r, r))
    state = reactive.Avoidance()
    drive(points, state)
    assert state.edge is not None
    assert state.axis == pytest.approx(angle, abs=.025)


def depth_view():
    image = np.zeros((120, 160))
    mount = np.array([[0., 0., 1., 0.], [-1., 0., 0., 0.],
                      [0., -1., 0., .9], [0., 0., 0., 1.]])
    return image, mount, (160, 100., 79.5), (120, 85., 59.5), None


def test_high_background_and_a_single_far_pixel_do_not_clear_a_low_cross_section():
    view = depth_view()
    image = view[0]
    image[:65] = 5.
    image[90, 65] = 5.
    probe = (view, np.array([1.]), (.5, .3), 0., -1, .6, .03)
    assert reactive.clear_flank_section(*probe) is None
    image[65:] = .5
    assert reactive.clear_flank_section(*probe) is None
    image[65:] = 5.
    assert reactive.clear_flank_section(*probe) == pytest.approx(1.)


@pytest.mark.parametrize("side", [-1, 1])
def test_occluded_partial_flank_blocks_return_despite_lateral_pivot_room(side):
    state = reactive.Avoidance(side=side, edge=(-1.35, -.75 * side),
                               target_heading=-side * .45, obstacle_depth=.34, edge_offset=.43)
    view = depth_view()
    view[0][:65] = 5.
    points = np.array([[3., r] for r in np.linspace(-1.8, 1.8, 41)])
    vx, wz = reactive.command(points, -.45 * side, 3., state, front=0., rear=.6,
                              half_width=.30, margin=.03, speed=.3, yaw_limit=1.,
                              braking=.45, hold=1., forward_floor=0., yaw_floor=.04,
                              yaw_gain=1., measured=(0., 0., 0.), dt=.1, forward_stop=.6,
                              flank_view=view)
    assert vx > 0.
    assert state.edge is not None
    assert state.flank_clear_depth is None
