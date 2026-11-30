import math

import pytest
from plugins.navi import kinematics as kin


def test_reference_brakes_before_bend_and_rolls_at_prefix_end():
    motion = kin.MotionCapabilities(limits=((0., .7), (0., 0.), (-.25, .25)), previous=(.65, 0., 0.))
    points = ((0., 0.), (.5, 0.), (.58, 0.), (.6, .02), (.6, .3), (.6, 1.))
    ref = kin.build_reference(points, motion)
    assert ref[1].reference_twist[0] < ref[0].reference_twist[0]
    assert ref[-1].reference_twist[0] > 0.
    assert kin.build_reference(points, motion, stop_at_end=True)[-1].reference_twist == (0., 0., 0.)


def test_reference_respects_signed_lateral_and_floor():
    motion = kin.MotionCapabilities(limits=((0., .6), (-.2, 0.), (-.4,.4)), floors=(.04,.05,.1,.1))
    right = kin.build_reference(((0., 0.), (1., 1.)), motion)[-1]
    assert -.2 <= right.reference_twist[1] <= -.05
    assert right.heading == 0.
    assert kin.build_reference(((0., 0.), (1., -1.)), motion)[-1].reference_twist[1] == 0.


def test_slow_start_and_published_acceleration_score():
    from plugins.navi import dwa
    from test_navi_dwa import _geometry
    from plugins.navi.motion import predict_motion
    cmd = (.03,0.,0.)
    trace = predict_motion((0.,0.,0.), (0.,0.,0.), cmd, hold_s=.4, latency_s=0.,
                           acceleration=(.2,.2,.2), braking=(.3,.3,.3), geometry=_geometry(), mode='body')
    options = dict(half_width=.25, limits=((0.,.3),(0.,0.),(-.6,.6)),progress_scale=.04,target=None)
    args = (cmd,trace,None,((0.,0.),(1.,0.)),(0.,0.,0.))
    score,progress,reason = dwa.score_candidate(*args, previous_acceleration=(.3,0.,0.), **options)
    assert reason is None and 0. < progress < .025
    other = dwa.score_candidate(*args, previous_acceleration=(-.3,0.,0.), **options)[0]
    assert score.jerk < other.jerk


def test_two_stage_brakes_and_cache_keys_include_both_commands_and_switch():
    from plugins.navi import dwa
    from plugins.navi.motion import FootprintSpec
    from test_navi_dwa import _geometry
    context = dwa.MotionContext((0.,0.,0.), (0.,0.,0.), 1., 0., _geometry(),
                                FootprintSpec(.2,.2,.2,0.,'body'), None, None, None, None, 0.)
    cache = dwa.PredictionCache()
    cmd = (.3,0.,.5)
    stage = (.4,(.3,0.,0.))
    trace,reused = cache.get(context,cmd,stage)
    assert not reused and trace.stopped and trace.velocities[-1] == pytest.approx((0.,0.,0.))
    assert cache.get(context,cmd,stage)[1]
    for other in ((.5,stage[1]), (.4,(.3,0.,-.3)), None):
        changed,reused = cache.get(context,cmd,other)
        assert not reused and changed.body_poses[-1] != trace.body_poses[-1]


def test_adaptive_search_refines_and_checks_multistage_bends_inside_budget():
    from test_navi_dwa import _run
    route = ((0.,0.),(.25,-.03),(.6,-.22),(1.2,-.24))
    diag = {}
    result = _run(route, diagnostics=diag)
    assert result is not None and result.trace.stopped
    assert diag['refined_candidates'] > 0
    assert diag['two_stage_evaluations'] > 0
    assert diag['sampled_candidates'] <= 64
    assert result.trace.command == result.command


def test_startup_and_mild_lateral_floor_preserve_forward_reference():
    motion = kin.MotionCapabilities(limits=((0.,.5),(-.2,.2),(-.6,.6)), floors=(.08,.10,.2,.12))
    reference = kin.build_reference(((0.,0.),(.08,.001),(.18,.004)), motion)
    assert reference[0].reference_twist[0] == .08
    assert all(p.reference_twist[0] >= .08 and p.reference_twist[1] == 0. for p in reference)


def test_short_turn_includes_initial_heading_and_reduces_lookahead():
    motion = kin.MotionCapabilities()
    bend = kin.build_reference(((0.,0.),(.09,.03),(.11,.14)), motion)
    assert bend[0].curvature > 0. and bend[1].curvature > bend[0].curvature
    assert bend[0].reference_twist[2] < 0.
    assert 0. < kin.adaptive_lookahead(bend,.1) <= bend[-1].arc_length


def test_retained_bend_refines_within_budget_and_keeps_held_command_stop():
    from test_navi_dwa import _run, _geometry
    from plugins.navi.motion import predict_motion
    diag = {}
    choice = _run(((0.,0.),(.28,-.04),(.66,-.21),(1.2,-.22)), diagnostics=diag, follow_published=True)
    assert choice and diag['refined_candidates'] and diag['two_stage_evaluations']
    assert diag['sampled_candidates'] <= 64
    actual = predict_motion((.1,0.,0.), (.1,0.,0.), choice.command, hold_s=1.,latency_s=0.,
                            acceleration=(.5,.5,1.),braking=(.45,.45,.8),geometry=_geometry(),mode='body')
    assert choice.trace.body_poses == actual.body_poses and choice.trace.stopped


def test_signed_omni_falls_back_to_yaw_and_reverse_tracks_its_body_heading():
    one_sided = kin.MotionCapabilities(limits=((0.,.3), (-.2,0.), (-.8,.8)))
    diagonal = kin.build_reference(((0.,0.), (.4,-.15), (1.,-.3)), one_sided)
    assert diagonal[-1].reference_twist[0] > 0.
    assert diagonal[-1].heading < 0.
    reverse = kin.MotionCapabilities(limits=((-.25,0.),(0.,0.),(-.5,.5)))
    straight = kin.build_reference(((0.,0.),(-.5,0.),(-1.,0.)), reverse)
    assert all(-.25 <= point.reference_twist[0] < 0. for point in straight)
    assert all(abs(math.remainder(point.heading, math.tau)) < 1e-8 for point in straight)


def test_only_staged_braking_tail_intersects_obstacle():
    from dataclasses import replace
    import numpy as np
    from plugins.navi import dwa, local_path
    from plugins.navi.motion import FootprintSpec
    from test_navi_dwa import _geometry

    cmd = (.5, 0., 1.)
    context = dwa.MotionContext(cmd, cmd, 1.6, 0., _geometry(), FootprintSpec(.025,.025,.025,0.,'body'),
                                None, None, None, None, 0.)
    first = context.predict(cmd)
    staged = context.predict(cmd, (.4, (.5,0.,0.)))
    obstacle = local_path.ObstacleSquares(np.asarray([staged.body_poses[-1][:2]]), 0.)
    occupied = replace(context, occupied=obstacle)
    assert occupied.evaluate(first).accepted
    result = occupied.evaluate(staged)
    assert result.reason == 'footprint_collision'
