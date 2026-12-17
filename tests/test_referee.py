import numpy as np
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union

from src.geometry import Arc, BH, HARD, Pose, corners, pose_distance, rectangle, sweep_curve, worker_deficit


def test_rear_overhang_corner_scrape():
    p=Pose(0.,0.,np.pi/5)
    rear_right=corners(p)[0]
    direction=(rear_right-np.array([p.x,p.y]))
    direction/=np.linalg.norm(direction)
    spot=rear_right+.04*direction
    obstacle=Point(*spot).buffer(.02)
    assert Point(p.x,p.y).distance(obstacle) > HARD
    assert pose_distance(p,obstacle) < HARD
    assert not sweep_curve(lambda s:p,0.,0.,obstacle).hard_ok


def test_midbody_worker_intrusion():
    p=Pose(10.,0.,0.)
    worker=box(11.30,1.15,11.50,1.35)
    c=corners(p)
    front=LineString([c[1],c[2]])
    rear=LineString([c[0],c[3]])
    assert min(front.distance(worker),rear.distance(worker))>HARD+BH
    assert np.isclose(worker_deficit(rectangle(p),worker),.55)


def test_interstep_thin_gate_corner_sweep():
    # A front corner sweeps through a thin obstacle while the endpoint bodies miss.
    arc=Arc(Pose(0.,0.,np.pi/2-.01),.20,.12)
    mid=arc.length/2
    endpoints=unary_union([rectangle(arc.at(0.)),rectangle(arc.at(arc.length))])
    midpoint=rectangle(arc.at(mid))
    exclusive=midpoint.difference(endpoints)
    assert not exclusive.is_empty
    witness=exclusive.representative_point()
    reach=min(witness.distance(endpoints),witness.distance(midpoint.boundary))
    assert reach>0.
    obstacle=witness.buffer(reach/3)
    assert all(not rectangle(arc.at(s)).intersects(obstacle) for s in (0.,arc.length))
    assert arc.clearance(obstacle).collision
