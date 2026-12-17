import json
from pathlib import Path

import pytest

from scripts.run_anchors import load_layouts
from src.closed_loop import simulate
from src.grid_map import rasterize
from src.werling_planner import quintic, quartic, jet, steering_rate
from scripts.run_s1 import check_trace
import numpy as np


def test_endpoint_jets():
    for values in ((2.,.25,-.02,3.,.15,.05,6.), (0.,4.,0.,20.,0.,0.,8.)):
        a,b,c,d,e,f,t=values
        q=quintic(*values)
        np.testing.assert_allclose(jet(q,0.,t)[:3],[a,b,c])
        np.testing.assert_allclose(jet(q,1.,t)[:3],[d,e,f],atol=1e-11)
        q=quartic(a,b,c,e,f,t)
        np.testing.assert_allclose(jet(q,0.,t)[:3],[a,b,c])
        np.testing.assert_allclose(jet(q,1.,t)[1:3],[e,f],atol=1e-11)


def test_native_steering_rate_matches_time_derivative():
    from src.geometry import WHEELBASE
    p, a, j, sd = .23, .11, -.16, 3.
    dt = 1e-6

    def angle(delta):
        u = sd * delta
        v = p + a * u + .5 * j * u * u
        return np.arctan(WHEELBASE * (a + j * u) / (1. + v * v)**1.5)

    np.testing.assert_allclose(steering_rate(sd, p, a, j),
                               (angle(dt) - angle(-dt)) / (2 * dt), atol=1e-9)


@pytest.mark.parametrize('layout,expected', [('L5','primary_success'),('L_blocked','correct_stop'),
                                             ('L2_gap_9','primary_success')])
def test_werling_closed_loop_anchors(layout,expected):
    path=Path(__file__).resolve().parents[1]/'configs/frozen.json'
    tier=json.loads(path.read_text())['B1']['budget'] if path.exists() else 5
    scene=load_layouts()[layout]
    result=simulate(scene,rasterize(scene,.1,(0.,0.)),'B1',tier)
    r=result.summary
    assert r['status']==expected
    assert not r['collision'] and not r['hard_intrusion'] and r['unverified_brake_cycles']==0
    assert r['native_cycles']>0
    if layout=='L5':
        assert r['D_H_exec_cm']==0.
    if layout=='L_blocked':
        assert r['end_speed_mps']==0. and r['end_x_m']<24.1
    check_trace(result.trace)
