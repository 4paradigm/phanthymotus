import numpy as np

from plugins.navi import local_path as lp


def test_search_resumes_and_preserves_initial_motion():
    allowed = np.ones((13, 13), bool)
    allowed[5:8, 6] = False
    budget = lp.SearchBudget(1)
    kwargs = dict(search_budget=budget, initial_direction=(0., -1.))
    assert lp.shortest_path(allowed, (3, 6), (10, 6), **kwargs) is None
    assert budget.exhausted
    budget.refill(5000)
    path = lp.shortest_path(allowed, (3, 6), (10, 6), **kwargs)
    assert path[1][1] < 6
    assert path[-1] == (10, 6)


def test_search_shortcuts_respect_integrated_cost():
    allowed = np.ones((20, 20), bool)
    cost = np.zeros_like(allowed, float)
    direct = lp.shortest_path(allowed, (2, 2), (16, 9), cell_cost=cost, any_angle=True)
    assert len(direct) < 5
    cost[6:12, 3:9] = 100.
    detour = lp.shortest_path(allowed, (2, 2), (16, 9), cell_cost=cost, any_angle=True)
    for a, b in zip(detour, detour[1:]):
        for r, c in np.rint(np.linspace(a, b, 51)).astype(int):
            assert cost[r, c] == 0.


def test_first_corner_of_three_point_route_is_relaxed():
    geometry = lp.Geometry(None, None, np.eye(4), .14, .14, None)
    allowed = np.ones(lp.SHAPE, bool)
    points = ((0., 0.), (.4, 0.), (.4, .4))
    curve = lp._round_grid_route(points, allowed, geometry, ~allowed, .12)
    assert curve[0] == points[0] and curve[-1] == points[-1]
    assert points[1] not in curve
    assert len(curve) > 3


def test_corridor_shape_preserves_other_cost_layers():
    geometry = lp.Geometry(None, None, np.eye(4), .14, .14, None)
    occupied = (np.isclose(lp.RIGHT, -.5) | np.isclose(lp.RIGHT, .5)) & (lp.FORWARD > .2)
    def shaped(base):
        return lp._detour_shape_cost(base, ~occupied, occupied, ([], []), geometry,
                                     .12, .12, lp.START, (2., 0.), False)[0]
    assert np.allclose(shaped(np.ones(lp.SHAPE)) - shaped(np.zeros(lp.SHAPE)), 1.)


def test_motion_route_extends_sideways_along_full_width_wall():
    from plugins.navi.kinematics import MotionCapabilities
    geometry = lp.Geometry(None,None,np.eye(4),.15,.15,None)
    wall = np.isclose(lp.FORWARD,1.15)
    motion = MotionCapabilities(limits=((0.,.45),(-.3,.3),(-.8,.8)))
    status = {}
    path = lp.clearance_route((~wall,wall),geometry,.15,(2.7,0.),.45,(0.,0.),
                              motion=motion,search_budget=lp.SearchBudget(256),search_status=status)
    assert path and path.reachable_prefix
    assert abs(path.points[-1][1])>.85
    assert max(point[0] for point in path.points)<1.15


def test_motion_route_respects_deadline_without_declaring_geometric_failure():
    from plugins.navi.kinematics import MotionCapabilities
    geometry = lp.Geometry(None,None,np.eye(4),.15,.15,None)
    box = (abs(lp.FORWARD-1.)<.1)&(abs(lp.RIGHT)<.15)
    status = {}
    path = lp.clearance_route((~box,box),geometry,.15,(2.5,0.),.5,(0.,0.),
                              motion=MotionCapabilities(),search_budget=lp.SearchBudget(256,lambda:0.),
                              search_status=status)
    assert path is None
    assert status == {"complete":False,"reason":"budget"}


def test_swept_offset_pivot_and_signed_axis_limits():
    from plugins.navi.kinematics import MotionCapabilities
    geometry = lp.Geometry(None,None,np.eye(4),.30,.12,None,rotation_center=(.1,0.))
    occupied = np.isclose(lp.FORWARD,.35)&np.isclose(lp.RIGHT,.05)
    start = lp.START[0]+2,lp.START[1]
    motion = MotionCapabilities(limits=((0.,.4),(0.,.25),(0.,0.)))
    model = lp._RoutePrimitives(occupied,geometry,.12,0.,motion,start)
    assert not model(start,(start[0]+1,start[1]),0.,0.)
    assert not model(start,(start[0],start[1]+1),0.,np.pi/2)
    assert model(start,(start[0],start[1]-1),0.,-np.pi/2)


def test_differential_arc_and_omni_chord_have_distinct_body_heading():
    from plugins.navi.kinematics import MotionCapabilities
    geometry = lp.Geometry(None,None,np.eye(4),.15,.15,None)
    empty = np.zeros(lp.SHAPE,bool)
    start = lp.START
    end = start[0]+8,start[1]+2
    for lateral in (False,True):
        motion = MotionCapabilities(limits=((0.,.45),(-.3,.3) if lateral else (0.,0.),(-.8,.8)))
        model = lp._RoutePrimitives(empty,geometry,.13,0.,motion,start)
        options = model(start,end,0.,np.arctan(.25))
        assert options
        points,headings = model.describe(start,end,0.,options[0][0])
        if lateral:
            assert headings==(0.,0.)
        else:
            assert len(points)>2
            assert headings[0]==0. and headings[-1]>np.arctan(.25)
            assert points[1][1]/points[1][0]<.05


def test_rolling_repair_keeps_clear_prefix_and_suffix():
    from plugins.navi.kinematics import MotionCapabilities
    geometry = lp.Geometry(None,None,np.eye(4),.12,.12,None)
    occupied = np.isclose(lp.FORWARD,1.1) & (abs(lp.RIGHT)<.12)
    old = ((0.,0.),(.35,0.),(.6,0.),(1.35,0.),(1.65,0.),(2.,0.))
    plan = lp.clearance_route((~occupied,occupied),geometry,.13,(2.5,0.),.5,(0.,0.),
                              previous=old,motion=MotionCapabilities(limits=((0.,.45),(-.3,.3),(-.8,.8))),
                              search_budget=lp.SearchBudget(512))
    assert plan
    assert old[1] in plan.points and old[-2:] == plan.points[-2:]
    assert any(abs(r)>.20 for f,r in plan.points)


def test_differential_u_escape_can_first_move_away_from_goal():
    from plugins.navi.kinematics import MotionCapabilities
    geometry = lp.Geometry(None,None,np.eye(4),.1,.1,None)
    wall = (np.isclose(lp.FORWARD,.55)&(abs(lp.RIGHT)<=.55))
    arms = (np.isclose(abs(lp.RIGHT),.55)&(lp.FORWARD>=-.35)&(lp.FORWARD<=.55))
    occupied = wall|arms
    plan = lp.clearance_route((~occupied,occupied),geometry,.1,(1.75,0.),.3,(0.,0.),
                              motion=MotionCapabilities(),search_budget=lp.SearchBudget(1024))
    assert plan
    assert min(f for f,r in plan.points)<-.35
    assert plan.points[-1][0]>.75


def test_adopted_width_can_pass_in_a_narrow_observed_lane():
    from plugins.navi.kinematics import MotionCapabilities
    geometry = lp.Geometry(None,None,np.eye(4),.20,.16,None)
    walls = np.isclose(abs(lp.RIGHT),.2)
    plan = lp.clearance_route((~walls,walls),geometry,.16,(2.,0.),.4,(0.,0.),
                              motion=MotionCapabilities(),search_budget=lp.SearchBudget(128))
    assert plan and not plan.reachable_prefix
    assert all(abs(r)<.015 for _,r in plan.points)
    assert lp._route_splice_clear(np.asarray(plan.points),0.,geometry,lp.occupied_squares(walls),.16,0.,False)


def test_unknown_detour_loses_to_observed_mirror_route():
    from plugins.navi.kinematics import MotionCapabilities
    geometry = lp.Geometry(None,None,np.eye(4),.12,.12,None)
    post = (abs(lp.FORWARD-1.1)<.1)&(abs(lp.RIGHT)<.13)
    free = (~post)&(lp.RIGHT<.15)
    motion = MotionCapabilities(limits=((0.,.45),(-.3,.3),(-.8,.8)))
    plan = lp.clearance_route((free,post),geometry,.13,(2.5,0.),.45,(0.,0.),motion=motion,
                              search_budget=lp.SearchBudget(512))
    assert plan and min(r for _,r in plan.points)<-.22
    assert max(r for _,r in plan.points)<.15


def test_live_search_follows_measured_entrance_on_either_side():
    from plugins.navi.kinematics import MotionCapabilities
    geometry = lp.Geometry(None,None,np.eye(4),.12,.12,None)
    post = (abs(lp.FORWARD-.95)<.12)&(abs(lp.RIGHT)<.15)
    for side in (-1.,1.):
        motion = MotionCapabilities(limits=((0.,.5),(-.5,.5),(-1.,1.)), measured=(.2,-side*.32,0.))
        path = lp.clearance_route((~post,post),geometry,.14,(2.3,0.),.4,(0.,0.),
                                  motion=motion,search_budget=lp.SearchBudget(512))
        assert path and side*next(r for f,r in path.points if abs(r)>.15)>0.
