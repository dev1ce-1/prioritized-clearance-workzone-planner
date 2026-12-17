import numpy as np
from shapely.geometry import MultiPoint, Polygon

from scripts.run_anchors import load_layouts
from src.closed_loop import Accepted, verify_previous
from src.geometry import Arc, Pose, State, corners
from src.grid_map import rasterize
from src.observed_sweep import arc_observed_safe, hull_pair, path_observed_clearance, polygon_gap
from src.path_planners import path_clearance, plan_path
from src.speed_planner import solve_speed


def test_compiled_observation_matches_geos_oracle():
    layouts = load_layouts()
    source = np.random.default_rng(24)
    for name in ('L2', 'L_blocked'):
        obs = rasterize(layouts[name], .1, (0., 0.))
        for _ in range(100):
            x, y, heading = source.uniform([0., -3., -.65], [60., 3., .65])
            arc = Arc(Pose(x, y, heading), source.uniform(-.215, .215), source.uniform(0., .12))
            first, last = corners(arc.at(0.)), corners(arc.at(arc.length))
            hull, n = hull_pair(first, last)
            target = MultiPoint(np.vstack((first, last))).convex_hull
            np.testing.assert_allclose(polygon_gap(first, 4, obs.rectangles), Polygon(first).distance(obs.occupied), atol=2e-10)
            np.testing.assert_allclose(polygon_gap(hull, n, obs.rectangles), target.distance(obs.occupied), atol=2e-10)
            assert arc_observed_safe(arc, obs) == arc.clearance(obs.occupied).hard_ok

    obs = rasterize(layouts['L2'], .1, (0., 0.))
    plan = plan_path(obs, State(Pose(0., 0., 0.), 4., 0.), 'Ours', 0.)
    assert plan.path is not None
    np.testing.assert_allclose(path_observed_clearance(plan.path, obs),
                               path_clearance(plan.path, obs.side_polygons), atol=1e-8)


def test_previous_path_must_pass_the_current_observation():
    layouts = load_layouts()
    road = rasterize(layouts['L5'], .1, (0., 0.))
    blocked = rasterize(layouts['L_blocked'], .1, (0., 0.))
    state = State(Pose(0., 0., 0.), 4., 0.)
    plan = plan_path(road, state, 'B4', 0.)
    profile = solve_speed(plan.path, state.speed, False).profile
    previous = Accepted(plan.path, profile, False)
    command, _, _, why = verify_previous(previous, state, road)
    assert command is not None and why == 'continue_prev'
    command, _, _, why = verify_previous(previous, state, blocked)
    assert command is None and why == 'previous_observed_sweep'
