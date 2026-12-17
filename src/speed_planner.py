"""Arc-length speed QP and physically executable braking fallback."""
from dataclasses import dataclass

import numpy as np
from scipy import sparse as sp

from .geometry import STEER_RATE_MAX, WHEELBASE, step
from .path_planners import convex_qp
from .observed_sweep import arc_observed_safe

ROAD_SPEED = 6.
LAT_LIMIT = 2.
BRAKE = 3.
ACCEL = 2.
ARC_STEP = .25


@dataclass
class SpeedProfile:
    s_to_arc_s: np.ndarray
    s_to_arc_u: np.ndarray
    u: np.ndarray
    b: np.ndarray
    a: np.ndarray

    def command(self,station,speed,dt):
        arc=float(np.interp(station,self.s_to_arc_s,self.s_to_arc_u))
        k=int(np.clip(np.searchsorted(self.u,arc,side='right')-1,0,len(self.a)-1))
        lo=max(0.,speed-BRAKE*dt)
        hi=min(ROAD_SPEED,speed+ACCEL*dt)
        next_v=float(np.clip(speed+self.a[k]*dt,lo,hi))
        # Match the spatial speed profile at the distance traveled during this
        # execution step. This handles acceleration changes inside a 50 Hz step.
        for _ in range(5):
            next_arc=arc+.5*(speed+next_v)*dt
            ref=np.sqrt(max(0.,np.interp(next_arc,self.u,self.b)))
            next_v=float(np.clip(ref,lo,hi))
        return (next_v-speed)/dt


@dataclass
class SpeedResult:
    profile: object
    reason: str
    initial_cap_b: float
    limiting_station: float
    limiting_constraint: str


def arc_samples(path):
    # Gauss quadrature on each small subinterval respects every cubic piece boundary.
    a=path.stations[:-1]
    widths=np.diff(path.stations)
    f=np.linspace(0.,1.,13)
    s=np.r_[(a[:,None]+widths[:,None]*f[:-1]).ravel(),path.stations[-1]]
    nodes,weights=np.polynomial.legendre.leggauss(6)
    d=np.diff(s)/2.
    q=(s[:-1,None]+d[:,None]*(nodes+1.)).ravel()
    _,p,_,_=path.evaluate(q)
    arc=np.r_[0.,np.cumsum(d*(np.sqrt(1.+p*p).reshape(-1,len(nodes)) @ weights))]
    return s,arc


def limit_components(path,s):
    _,p,a,j=path.evaluate(s)
    x=1.+p*p
    k=a/x**1.5
    k_derivative=(j*x-3.*p*a*a)/x**3.5
    steer_derivative=WHEELBASE*k_derivative/(1.+(WHEELBASE*k)**2)
    lat=LAT_LIMIT/np.maximum(abs(k),1e-12)
    turn=(STEER_RATE_MAX/np.maximum(abs(steer_derivative),1e-12))**2
    return np.stack((np.full_like(lat,ROAD_SPEED**2),lat,turn),axis=-1)


def solve_speed(path,v0,terminal_stop,reference_profile=None):
    s,arc=arc_samples(path)
    u=np.linspace(0.,arc[-1],max(2,int(np.ceil(arc[-1]/ARC_STEP))+1))
    ds=np.diff(u)
    su=np.interp(u,arc,s)
    # Assign dense within-interval caps to both neighboring QP knots. Evaluate
    # the left side of jerk discontinuities as well as their right side.
    components=limit_components(path,su)
    i=np.clip(np.searchsorted(u,arc,side='right')-1,0,len(u)-2)
    local=np.minimum(limit_components(path,s),limit_components(path,np.nextafter(s,-np.inf)))
    np.minimum.at(components,i,local)
    np.minimum.at(components,i+1,local)
    names=('road_speed','lateral_acceleration','steering_rate','terminal_stop')
    stop=np.full((len(u),1),np.inf)
    if terminal_stop:
        stop[-1,0]=0.
    components=np.column_stack((components,stop))
    hi=components.min(axis=1)
    location,rule=np.unravel_index(np.argmin(components+2*BRAKE*u[:,None]),components.shape)
    upper=hi.copy()
    for k in range(len(upper)-2,-1,-1):
        upper[k]=min(upper[k],upper[k+1]+2*BRAKE*ds[k])
    diagnostic=(float(upper[0]),float(su[location]),names[rule])
    if v0*v0>upper[0]+2e-7:
        return SpeedResult(None,'initial_speed_above_backwards_envelope',*diagnostic)

    n=len(u)
    diff=sp.diags((-1./(2*ds),1./(2*ds)),(0,1),shape=(n-1,n),format='csc')
    dd=(sp.diags((-np.ones(n-2),np.ones(n-2)),(0,1),shape=(n-2,n-1),format='csc') @ diff
        if n>2 else sp.csc_matrix((0,n)))
    form=2*(sp.eye(n,format='csc')+.1*(diff.T @ diff)+.2*(dd.T @ dd))
    reference=hi
    if reference_profile is not None:
        prev_sigma=np.interp(su,reference_profile.s_to_arc_s,reference_profile.s_to_arc_u)
        reference=np.minimum(hi,np.interp(prev_sigma,reference_profile.u,reference_profile.b))
    low_b=np.zeros(n)
    hi_b=upper.copy()
    low_b[0]=hi_b[0]=v0*v0
    try:
        b,_=convex_qp(form,-2*reference,sp.vstack((sp.eye(n),diff),format='csc'),
                      np.r_[low_b,np.full(n-1,-BRAKE)],np.r_[hi_b,np.full(n-1,ACCEL)])
    except ValueError as error:
        return SpeedResult(None,'speed_qp_'+str(error),*diagnostic)
    return SpeedResult(SpeedProfile(s,arc,u,np.maximum(0.,b),np.clip(diff @ b,-BRAKE,ACCEL)),
                       'verified',*diagnostic)


def braking_backup(state, observation, dt, follow=None):
    """Return a verified full braking sequence, using only observed occupied cells."""
    if state.speed<=1e-9:
        return [] if arc_observed_safe(step(state,state.steer,0.,dt)[1],observation) else None
    guides=[follow,lambda _:0.,lambda _:state.steer] if follow is not None else [lambda _:0.,lambda _:state.steer]
    for guide in guides:
        sim=state
        commands=[]
        while sim.speed>1e-9:
            target=guide(sim)
            previous=sim
            sim,arc=step(sim,target,-BRAKE,dt)
            if previous.speed**2*abs(arc.curvature)>LAT_LIMIT+1e-6:
                break
            if not arc_observed_safe(arc,observation):
                break
            commands.append((target,-BRAKE))
        else:
            return commands
    return None



def verified_brake_sequence(state,observation,commands,dt):
    if commands is None:
        return False
    if not commands:
        return state.speed<=1e-9 and arc_observed_safe(step(state,state.steer,0.,dt)[1],observation)
    for target,accel in commands:
        old=state
        state,arc=step(state,target,accel,dt)
        if old.speed**2*abs(arc.curvature)>LAT_LIMIT+1e-6 or not arc_observed_safe(arc,observation):
            return False
    return state.speed<=1e-9
