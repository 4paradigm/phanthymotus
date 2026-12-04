import numpy as np
import pytest

from plugins.navi import reactive


def command_at_exit(gate, center, gap, *, near_post=False, observed=True, distance=.50):
    state = reactive.Avoidance(opening=(gate, center, gap), opening_yaw=.22, front_blocked=True)
    points = [[distance, lateral] for lateral in (-.06, 0., .06, .12, .18)]
    if near_post:
        points.append((.06, .04))
    result = reactive.command(
        np.asarray(points), .18, 3., state, front=0., rear=.46, half_width=.20, margin=.02,
        speed=.4, yaw_limit=1., braking=.45, hold=1.25, forward_floor=0.,
        yaw_floor=0., yaw_gain=.75, measured=(0., 0., 0.), dt=.1, target_observed=observed,
        forward_stop=.60, front_clearance=.06 if near_post else distance,
    )
    return state, result


def test_blocked_exit_can_turn_between_jambs_while_the_front_stays_braked():
    state, (vx, wz) = command_at_exit(-.46, -.03, .95)
    assert state.opening is None
    assert vx == 0. and wz > 0.


@pytest.mark.parametrize(("gate", "center", "gap", "post", "visible"), [
    (-.35, -.03, .95, False, True),  # Rear midpoint still in the doorway.
    (-.46, -.03, .60, False, True),  # Footprint fits straight, but its turning circle does not.
    (-.46, -.23, .95, False, True),  # Turning circle reaches the nearer jamb.
    (-.46, -.03, .95, True, True),   # Fresh obstacle inside the circle.
    (-.46, -.03, .95, False, False),  # No observed target to resume toward.
])
def test_blocked_exit_holds_the_passage_when_turning_is_unverified(gate, center, gap, post, visible):
    state, _ = command_at_exit(gate, center, gap, near_post=post, observed=visible)
    assert state.opening is not None


def test_a_prior_front_stop_does_not_release_a_currently_clear_exit():
    state, (vx, _) = command_at_exit(-.46, -.03, .95, distance=2.)
    assert state.opening is not None
    assert vx > 0.
