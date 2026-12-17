"""Independent continuous geometry and the exact constant-steer bicycle step."""
from dataclasses import dataclass

import numpy as np
from shapely.geometry import MultiPoint, Polygon
from shapely.ops import unary_union

WHEELBASE = 2.8
REAR, FRONT, HALF_WIDTH = -.9, 3.7, .9
HARD, BH, BL = .20, .60, .20
STEER_MAX, STEER_RATE_MAX = .55, .60
OFFSETS = np.array([-.90, .25, 1.40, 2.55, 3.70])
BODY = np.array([[REAR,-HALF_WIDTH],[FRONT,-HALF_WIDTH],[FRONT,HALF_WIDTH],[REAR,HALF_WIDTH]])
RADIUS = float(np.max(np.linalg.norm(BODY,axis=1)))
CERT = 2e-6
PAD = 2e-9


@dataclass(frozen=True)
class Pose:
    x: float
    y: float
    yaw: float


@dataclass(frozen=True)
class State:
    pose: Pose
    speed: float
    steer: float


@dataclass(frozen=True)
class Bounds:
    lower: float
    upper: float

    @property
    def collision(self):
        return self.upper == 0. or self.lower <= 0.

    @property
    def hard_ok(self):
        return self.lower >= HARD-CERT


def corners(pose):
    c,s = np.cos(pose.yaw),np.sin(pose.yaw)
    return BODY @ np.array([[c,s],[-s,c]]) + [pose.x,pose.y]


def rectangle(pose):
    return Polygon(corners(pose))


def pose_distance(pose, obstacles):
    return float(rectangle(pose).distance(obstacles)) if not obstacles.is_empty else float('inf')


def hull_lower(a, b, length, second_bound, obstacles):
    if obstacles.is_empty:
        return float('inf')
    hull = MultiPoint(np.vstack((a,b))).convex_hull
    # Every intermediate body point is within M * length^2 / 8 of its endpoint chord.
    return max(0.,hull.distance(obstacles)-second_bound*length*length/8.-PAD)


def sweep_curve(pose_at, length, second_bound, obstacles, tol=CERT):
    """Bound the distance of a moving rectangle to a static polygon over the entire interval."""
    if obstacles.is_empty:
        return Bounds(float('inf'),float('inf'))
    a,b = corners(pose_at(0.)),corners(pose_at(length))
    upper = min(Polygon(a).distance(obstacles),Polygon(b).distance(obstacles))
    if upper == 0. or length == 0.:
        return Bounds(float(upper),float(upper))
    lower = float('inf')
    pending = [(0.,a,length,b,0)]
    while pending:
        x,p,y,q,depth = pending.pop()
        lo = hull_lower(p,q,y-x,second_bound,obstacles)
        need_hard_resolution = lo < HARD-CERT and upper >= HARD-CERT
        if depth >= 18 or (lo >= upper-tol and not need_hard_resolution):
            lower = min(lower,lo)
            continue
        mid = (x+y)/2.
        cm = corners(pose_at(mid))
        upper = min(upper,Polygon(cm).distance(obstacles))
        if upper == 0.:
            return Bounds(0.,0.)
        pending.extend([(x,p,mid,cm,depth+1),(mid,cm,y,q,depth+1)])
    return Bounds(float(min(lower,upper)),float(upper))


@dataclass(frozen=True)
class Arc:
    start: Pose
    curvature: float
    length: float

    def at(self, travel):
        t = self.curvature*travel
        d = travel*np.sinc(t/(2*np.pi))
        heading_mid = self.start.yaw+t/2
        return Pose(float(self.start.x+d*np.cos(heading_mid)),
                    float(self.start.y+d*np.sin(heading_mid)), float(self.start.yaw+t))

    @property
    def second_bound(self):
        return abs(self.curvature)+RADIUS*self.curvature**2

    def clearance(self, obstacles):
        return sweep_curve(self.at,self.length,self.second_bound,obstacles)


def step(state, steer_target, accel, dt):
    steer = float(np.clip(steer_target,state.steer-STEER_RATE_MAX*dt,state.steer+STEER_RATE_MAX*dt))
    steer = float(np.clip(steer,-STEER_MAX,STEER_MAX))
    accel = float(np.clip(accel,-3.,2.))
    active = min(dt,-state.speed/accel) if accel<0 else dt
    travel = max(0.,state.speed*active+.5*accel*active**2)
    arc = Arc(state.pose,float(np.tan(steer)/WHEELBASE),travel)
    return State(arc.at(travel),max(0.,state.speed+accel*dt),steer),arc


def truth_polygons(layout):
    rows = [(item,Polygon(item['vertices'])) for item in layout['obstacles']]
    if any(p.is_empty or not p.is_valid for _,p in rows):
        raise ValueError('Invalid continuous truth polygon')
    gates = {}
    for key in (1,2):
        polys = [p for row,p in rows if row['tag']=='H' and row['gate']==key]
        if polys:
            gates[key] = unary_union(polys)
    return unary_union([p for _,p in rows]),gates


def worker_deficit(body, worker):
    return max(0.,HARD+BH-float(body.distance(worker)))


def worker_windows(arc, worker):
    """Exact arc windows where the rectangle's longitudinal projection meets a worker zone."""
    from scipy.optimize import brentq

    xmin,_,xmax,_=worker.bounds
    end=arc.length
    def overlap(u):
        xs=corners(arc.at(u))[:,0]
        return xs.max()>=xmin-1e-10 and xs.min()<=xmax+1e-10
    if end==0.:
        return [(0.,0.)] if overlap(0.) else []
    k=arc.curvature
    start_yaw=arc.start.yaw
    end_yaw=arc.at(end).yaw
    if min(np.cos(start_yaw),np.cos(end_yaw))-RADIUS*abs(k)>1e-6 and abs(end_yaw-start_yaw)<.1:
        def front(u):
            return np.max(corners(arc.at(u))[:,0])-xmin
        def rear(u):
            return np.min(corners(arc.at(u))[:,0])-xmax
        if front(end)<0. or rear(0.)>0.:
            return []
        a=brentq(front,0.,end,xtol=1e-12) if front(0.)<0. else 0.
        if rear(a)>1e-10:
            return []
        b=brentq(rear,a,end,xtol=1e-12) if rear(end)>0. and rear(a)<0. else end if rear(end)<=0. else a
        return [(a,b)]

    # Each corner has dX/du = (1-k*q) cos(psi)-k*d sin(psi).
    # Split at its extrema, and then bracket each crossing of the worker window edge.
    edges={0.,end}
    for i,(d,q) in enumerate(BODY):
        knots=[0.,end]
        if k!=0.:
            phase=np.arctan2(-k*d,1.-k*q)+np.pi/2.
            yaw_min,yaw_max=sorted((start_yaw,end_yaw))
            lo=int(np.ceil((yaw_min-phase)/np.pi))
            hi=int(np.floor((yaw_max-phase)/np.pi))
            knots.extend(float(u) for u in ((phase+j*np.pi-start_yaw)/k for j in range(lo,hi+1)) if 0.<u<end)
        knots.sort()
        edges.update(knots)
        for a,b in zip(knots[:-1],knots[1:]):
            for target in (xmin,xmax):
                def f(u):
                    return corners(arc.at(u))[i,0]-target
                if f(a)*f(b)<0.:
                    edges.add(brentq(f,a,b,xtol=1e-12))
    ordered=sorted(edges)
    spans=[(a,b) for a,b in zip(ordered[:-1],ordered[1:]) if overlap((a+b)/2.)]
    return spans+[(u,u) for u in ordered if overlap(u) and not any(a<=u<=b for a,b in spans)]


def worker_interval_deficit(arc, worker):
    gaps=[sweep_curve(lambda u:arc.at(a+u),b-a,arc.second_bound,worker)
          for a,b in worker_windows(arc,worker)]
    if not gaps:
        return None
    return max(0.,HARD+BH-min(t.upper for t in gaps)),max(0.,HARD+BH-min(t.lower for t in gaps))
