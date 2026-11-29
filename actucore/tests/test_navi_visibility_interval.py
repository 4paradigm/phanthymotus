"""A stopped trajectory's uncertainty requires measured space around its path."""
import numpy as np
import pytest

from plugins.navi import local_path, policy


def test_wider_motion_interval_can_use_an_entire_measured_corridor():
    shadow = np.zeros(local_path.SHAPE, dtype=bool)
    shadow[70, 28] = True  # At 2.5 m, beyond this complete half-metre stop.
    poses = ((0., 0., 0.), (.25, 0., 0.), (.5, 0., 0.))
    assert policy.dwa_trace_visible(poses, shadow, padding_m=.09)


def test_unknown_side_cell_rejects_the_interval_even_when_the_nominal_path_is_clear():
    shadow = np.zeros(local_path.SHAPE, dtype=bool)
    shadow[40, 31] = True  # 1 m forward, 15 cm to the side.
    poses = ((0., 0., 0.), (1., 0., 0.))
    assert policy.dwa_trace_visible(poses, shadow, pad_cell=True)
    assert not policy.dwa_trace_visible(poses, shadow, padding_m=.12)


@pytest.mark.parametrize("padding", [.05, 10., float("inf"), float("nan")])
def test_interval_coverage_cannot_invent_space_beyond_the_grid(padding):
    shadow = np.zeros(local_path.SHAPE, dtype=bool)
    assert not policy.dwa_trace_visible(((0., 0., 0.), (1., 1.4, 0.)), shadow, padding_m=padding)


def test_an_entirely_outside_trajectory_is_not_measured_free_space():
    shadow = np.zeros(local_path.SHAPE, dtype=bool)
    assert not policy.dwa_trace_visible(((100., 100., 0.), (100.01, 100., 0.)), shadow, padding_m=.05)
