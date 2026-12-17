"""Werling-style joint sampling for the straight-reference workzone benchmark.

Sample spatial lateral quintics and time-domain longitudinal quartics/quintics.
Candidate costs and endpoint seeds use only observable corridor geometry.
"""
from dataclasses import dataclass, replace

import numpy as np
from numba import njit

from .geometry import CERT, FRONT, HALF_WIDTH, HARD, OFFSETS as BODY_SECTIONS, PAD, REAR, RADIUS, STEER_MAX, STEER_RATE_MAX, WHEELBASE
from .observed_sweep import hull_pair, polygon_gap, shape
from .speed_planner import ACCEL, BRAKE, LAT_LIMIT, ROAD_SPEED, SpeedProfile

DURATIONS = (3., 4.2, 2., 3.6, 2.5, 4.8, 1.4, 5.4, 5.9)
TARGET_SPEEDS = (6., 3., 1.25, 4.5, 2.25, .60, 5.25, 3.75, 1.75)
OFFSETS = (0., .70, -.70, .35, -.35, .92, -.92, .53, -.53)
BUDGETS = (3, 5, 7, 9)
CHECK_DT = .025


def quintic(x0, v0, a0, x1, v1, a1, duration):
    """Power coefficients in unit interval, derivatives supplied in physical units."""
    c0,c1,c2=x0,v0*duration,a0*duration**2/2
    x,v,a=x1-c0-c1-c2,v1*duration-c1-2*c2,a1*duration**2-2*c2
    return np.array((c0,c1,c2,10*x-4*v+.5*a,-15*x+7*v-a,6*x-3*v+.5*a))


def quartic(x0,v0,a0,v1,a1,duration):
    c0,c1,c2=x0,v0*duration,a0*duration**2/2
    v,a=v1*duration-c1-2*c2,a1*duration**2-2*c2
    return np.array((c0,c1,c2,v-a/3.,(a-2*v)/4.,0.))


@njit(cache=True)
def jet(c,u,scale):
    q0=c[0]+u*(c[1]+u*(c[2]+u*(c[3]+u*(c[4]+u*c[5]))))
    q1=(c[1]+u*(2*c[2]+u*(3*c[3]+u*(4*c[4]+u*5*c[5]))))/scale
    q2=(2*c[2]+u*(6*c[3]+u*(12*c[4]+u*20*c[5])))/(scale*scale)
    q3=(6*c[3]+u*(24*c[4]+u*60*c[5]))/(scale**3)
    return q0,q1,q2,q3


def coefficients_bound(c,order,length):
    poly=np.polynomial.Polynomial(c).deriv(order)
    roots=poly.deriv().roots()
    real=roots.real[(abs(roots.imag)<1e-10)&(roots.real>0.)&(roots.real<1.)]
    return float(np.max(abs(poly(np.r_[0.,1.,real])))/length**order)


@dataclass
class FrenetPath:
    origin: float
    length: float
    coefficients: np.ndarray
    stations: np.ndarray

    def evaluate(self,at):
        u=np.clip((np.asarray(at)-self.origin)/self.length,0.,1.)
        c=self.coefficients
        return tuple(np.polynomial.polynomial.polyval(u,np.polynomial.polynomial.polyder(c,k))
                     / self.length**k for k in range(4))

    def suffix(self,at):
        if not self.stations[0]-1e-8<=at<self.stations[-1]-1e-6:
            raise ValueError('Outside path suffix')
        return replace(self,stations=np.r_[at,self.stations[self.stations>at+1e-8]])

    def observed_safe(self,obs):
        p,a,j=[coefficients_bound(self.coefficients,k,self.length) for k in (1,2,3)]
        second=a+RADIUS*(j+(2*p+1)*a*a)
        return certify_frenet(self.origin,self.length,self.coefficients,self.stations[0],
                              self.stations[-1],second,obs.rectangles)


@njit(cache=True)
def frenet_box(s,origin,length,coeff):
    y,p,_,_=jet(coeff,(s-origin)/length,length)
    c=1./np.sqrt(1.+p*p)
    return shape(s,y,c,p*c)


@njit(cache=True)
def certify_frenet(origin,length,coeff,start,end,second,rects):
    """Exact rotated body samples plus a certified chord-sweep envelope."""
    n=max(1,int(np.ceil((end-start)/.25)))
    step=(end-start)/n
    stack=np.empty((16,3))
    a=start
    p=frenet_box(a,origin,length,coeff)
    if polygon_gap(p,4,rects)<HARD-CERT:
        return False
    for i in range(n):
        b=start+step*(i+1)
        q=frenet_box(b,origin,length,coeff)
        if polygon_gap(q,4,rects)<HARD-CERT:
            return False
        hull,count=hull_pair(p,q)
        if polygon_gap(hull,count,rects)-second*step**2/8.-PAD<HARD-CERT:
            stack[0]=a,b,0.
            ptr=1
            while ptr:
                ptr-=1
                lo,hi,depth=stack[ptr]
                left=frenet_box(lo,origin,length,coeff)
                right=frenet_box(hi,origin,length,coeff)
                hull,count=hull_pair(left,right)
                if polygon_gap(hull,count,rects)-second*(hi-lo)**2/8.-PAD>=HARD-CERT:
                    continue
                mid=(lo+hi)/2.
                middle=frenet_box(mid,origin,length,coeff)
                if depth>=14 or polygon_gap(middle,4,rects)<HARD-CERT:
                    return False
                stack[ptr]=lo,mid,depth+1.
                stack[ptr+1]=mid,hi,depth+1.
                ptr+=2
        a,p=b,q
    return True


@njit(cache=True)
def steering_rate(sd,p,a,j):
    q=1.+p*p
    return WHEELBASE*(j*q-3.*p*a*a)*sd*np.sqrt(q)/(q**3+WHEELBASE**2*a*a)


@njit(cache=True)
def trajectory_metrics(longitudinal,lateral,duration,length,origin,route_x,route_y):
    n=max(2,int(np.ceil(duration/CHECK_DT)))
    previous=-np.inf
    value=0.
    for k in range(n+1):
        u=k/n
        s,sd,sdd,sddd=jet(longitudinal,u,duration)
        if sd< -1e-7 or s<previous-1e-8 or s>origin+length+1e-8:
            return np.inf
        previous=s
        y,p,a,j=jet(lateral,max(0.,min(1.,(s-origin)/length)),length)
        q=1.+p*p
        curvature=a/q**1.5
        velocity=sd*np.sqrt(q)
        accel=sdd*np.sqrt(q)+p*a*sd*sd/np.sqrt(q)
        steer=np.arctan(WHEELBASE*curvature)
        slew=abs(steering_rate(sd,p,a,j))
        if (velocity>ROAD_SPEED+1e-7 or accel>ACCEL+1e-7 or accel< -BRAKE-1e-7 or
                abs(steer)>STEER_MAX+1e-7 or slew>STEER_RATE_MAX+1e-7 or
                velocity**2*abs(curvature)>LAT_LIMIT+1e-7):
            return np.inf
        center=np.interp(s,route_x,route_y)
        cost=.65*(y-center)**2+.02*(sddd**2)+.015*sdd**2+.13*(j*sd**3+3*a*sd*sdd+p*sddd)**2
        value+=cost*(.5 if k==0 or k==n else 1.)
    return value/n


@njit(cache=True)
def product(lo,hi,left,right):
    a,b,c,d=lo*left,lo*right,hi*left,hi*right
    return min(a,b,c,d),max(a,b,c,d)


@njit(cache=True)
def squared(lo,hi):
    return (0. if lo<=0.<=hi else min(lo*lo,hi*hi)),max(lo*lo,hi*hi)


@njit(cache=True)
def derivative_range(coeff,a,b,scale,order,critical):
    x=jet(coeff,a,scale)[order]
    y=jet(coeff,b,scale)[order]
    lo,hi=min(x,y),max(x,y)
    for t in critical:
        if a<t<b:
            x=jet(coeff,t,scale)[order]
            lo,hi=min(lo,x),max(hi,x)
    return lo,hi


@njit(cache=True)
def continuous_dynamics(longitudinal,lateral,T,length,origin,roots_lon,roots_lat):
    # Bounds of the elementary derivatives are exact over each subinterval.
    # Interval products retain a conservative bound on the coupled Frenet terms.
    n=max(1,int(np.ceil(T/.10)))
    stack=np.empty((17,3))
    for i in range(n):
        stack[0]=i/n,(i+1)/n,0.
        ptr=1
        while ptr:
            ptr-=1
            a,b,depth=stack[ptr]
            vlo,vhi=derivative_range(longitudinal,a,b,T,1,roots_lon[0])
            if vlo < -1e-8:
                return False
            aa,ab=derivative_range(longitudinal,a,b,T,2,roots_lon[1])
            sa=(jet(longitudinal,a,T)[0]-origin)/length
            sb=(jet(longitudinal,b,T)[0]-origin)/length
            sa=max(0.,min(1.,sa))
            sb=max(0.,min(1.,sb))
            pa,pb=derivative_range(lateral,sa,sb,length,1,roots_lat[0])
            la,lb=derivative_range(lateral,sa,sb,length,2,roots_lat[1])
            ja,jb=derivative_range(lateral,sa,sb,length,3,roots_lat[2])
            plo,phi=squared(pa,pb)
            qlo,qhi=1.+plo,1.+phi
            alo,ahi=squared(la,lb)
            v0,v1=squared(vlo,vhi)
            n0,n1=product(aa,ab,qlo,qhi)
            o0,o1=product(pa,pb,la,lb)
            o0,o1=product(o0,o1,v0,v1)
            ax0,ax1=product(n0+o0,n1+o1,1./np.sqrt(qhi),1./np.sqrt(qlo))
            r0,r1=product(ja,jb,qlo,qhi)
            e0,e1=product(pa,pb,alo,ahi)
            slew=WHEELBASE*vhi*np.sqrt(qhi)*max(abs(r0-3.*e1),abs(r1-3.*e0))/(qlo**3+WHEELBASE**2*alo)
            threshold=1e-7
            if (v1*qhi<=(ROAD_SPEED+threshold)**2 and ax0>=-BRAKE-threshold and ax1<=ACCEL+threshold
                and np.arctan(WHEELBASE*np.sqrt(ahi)/qlo**1.5)<=STEER_MAX+threshold
                and np.sqrt(ahi)*v1/np.sqrt(qlo)<=LAT_LIMIT+threshold
                and slew<=STEER_RATE_MAX+threshold):
                continue
            if depth>=15:
                return False
            m=(a+b)/2.
            stack[ptr]=a,m,depth+1.
            stack[ptr+1]=m,b,depth+1.
            ptr+=2
    return True


def critical_roots(c,orders):
    out=np.full((len(orders),4),np.nan)
    for i,order in enumerate(orders):
        roots=np.polynomial.Polynomial(c).deriv(order+1).roots()
        real=roots.real[(abs(roots.imag)<1e-9)&(roots.real>0.)&(roots.real<1.)]
        out[i,:len(real)]=real
    return out


def corridor_reference(obs,stop):
    widths=obs.limits[:,1]-obs.limits[:,0]
    narrow=np.isfinite(widths)&(widths<4.2)&(obs.x<stop+FRONT)
    spans=np.flatnonzero(np.diff(np.r_[False,narrow,False])).reshape(-1,2)
    stations=[float(obs.x[0])]
    centers=[0.]
    gates=[]
    for a,b in spans:
        lo,hi=obs.limits[a:b].T
        left,right=np.max(lo)+HALF_WIDTH+HARD,np.min(hi)-HALF_WIDTH-HARD
        if left>right:
            continue
        middle=(left+right)/2.
        center=float(middle if np.min(widths[a:b])<3.0 else np.clip(0.,left,right))
        gates.append((float(obs.x[a]),float(obs.x[b-1]+obs.res),left,right,center))
    for i,(a,b,lo,hi,c) in enumerate(gates):
        entry=exit=c
        # Prepare for a spatially coupled next corridor using only its free
        # opening. The projected space available between the body ends shrinks
        # for close gates, so sample away from a purely centered exit.
        if i+1<len(gates):
            after=gates[i+1]
            free=max(0.,after[0]-b-(FRONT-REAR))
            swing=after[4]-c
            swing=np.sign(swing)*max(0.,abs(swing)-.25*free)
            exit=float(np.clip(c+swing,lo+.025 if hi-lo>.05 else lo,
                               hi-.025 if hi-lo>.05 else hi))
        if i:
            before=gates[i-1]
            free=max(0.,a-before[1]-(FRONT-REAR))
            swing=before[4]-c
            swing=np.sign(swing)*max(0.,abs(swing)-.25*free)
            entry=float(np.clip(c+swing,lo+.025 if hi-lo>.05 else lo,
                                hi-.025 if hi-lo>.05 else hi))
        stations.extend([a-FRONT,b-REAR])
        centers.extend([entry,exit])
    stations.append(stop+FRONT+1.)
    centers.append(0.)
    order=np.argsort(stations,kind='stable')
    xx,ii=np.unique(np.asarray(stations)[order],return_index=True)
    return xx,np.asarray(centers)[order][ii]


def endpoint_band(obs,x,center,slope=0.):
    if abs(slope)>1e-7:
        try:
            bounds,_=obs.section(x+BODY_SECTIONS)
        except ValueError:
            return center,center,center
        lo=np.max(bounds[:,0]+HALF_WIDTH+HARD-BODY_SECTIONS*slope)
        hi=np.min(bounds[:,1]-HALF_WIDTH-HARD-BODY_SECTIONS*slope)
        if lo<=hi:
            return float(np.clip(center,lo,hi)),float(lo),float(hi)
        return center,center,center
    mask=(obs.x+obs.res>x+REAR+1e-9)&(obs.x<x+FRONT-1e-9)
    if not np.any(mask):
        return center,center,center
    limits=obs.limits[mask]
    if not np.isfinite(limits).all():
        return center,center,center
    lo=np.max(limits[:,0])+HALF_WIDTH+HARD
    hi=np.min(limits[:,1])-HALF_WIDTH-HARD
    if lo>hi:
        return center,center,center
    center=float(np.clip(center,lo,hi))
    return center,max(lo,center-1.),min(hi,center+1.)


def native_speed(path, longitudinal,duration):
    times=np.linspace(0.,1.,int(np.ceil(duration/CHECK_DT))+1)
    s=np.polynomial.polynomial.polyval(times,longitudinal)
    speed_s=np.polynomial.polynomial.polyval(times,np.polynomial.polynomial.polyder(longitudinal))/duration
    _,p,_,_=path.evaluate(s)
    q=np.sqrt(1.+p*p)
    nodes,weights=np.polynomial.legendre.leggauss(5)
    ds=np.diff(s)
    _,mid_p,_,_=path.evaluate((s[:-1,None]+ds[:,None]*(nodes+1.)/2.).ravel())
    arc=np.r_[0.,np.cumsum(ds/2.*(np.sqrt(1.+mid_p**2).reshape(-1,len(nodes)) @ weights))]
    keep=np.r_[True,np.diff(arc)>1e-10]
    arc,s=arc[keep],s[keep]
    b=np.maximum(0.,speed_s[keep])**2*q[keep]**2
    return SpeedProfile(s,arc,arc,b,np.diff(b)/(2*np.diff(arc)))


@dataclass
class WerlingResult:
    path: object = None
    profile: object = None
    commands: object = None
    reserve: object = None
    terminal_stop: bool = False
    reason: str = 'no_native_candidate'
    sampled: int = 0
    dynamics_pass: int = 0
    sweep_checks: int = 0
    tightening_rounds: int = 0


def plan_werling(obs,state,tier,gate,goal=60.,previous_accel=0.):
    """Use the shared executor gate to accept the best feasible native pair."""
    tier=int(tier)
    if tier not in BUDGETS:
        raise ValueError('Unknown native budget')
    result=WerlingResult()
    origin=state.pose.x
    closure=obs.first_closure(origin,goal+FRONT+.85)
    stop=goal+.80 if closure is None else closure-FRONT-HARD-.06
    if stop-origin<.015:
        result.reason='native_visible_end'
        return result
    route_x,route_y=corridor_reference(obs,stop)
    p=np.tan(state.pose.yaw)
    a=np.tan(state.steer)/WHEELBASE*(1.+p*p)**1.5
    q=np.sqrt(1.+p*p)
    v0=state.speed/q
    sa0=(previous_accel-p*a*v0*v0/q)/q
    # Cubic boundary acceleration is measured. At standstill a braking command
    # has zero realized acceleration and is therefore not a negative seed.
    choices=[]
    for duration in DURATIONS[:tier]:
        for target in TARGET_SPEEDS[:tier]:
            raw=quartic(origin,v0,sa0,target,0.,duration)
            end=raw.sum()
            variants=[]
            if end<=stop+1e-8:
                variants.append(raw)
                candidates=route_x[(route_x>origin+.35)&(route_x<=stop)]
                if len(candidates):
                    x=float(candidates[np.argmin(abs(candidates-end))])
                    if abs(x-end)<1.6 and abs(x-end)>1e-4:
                        variants.append(quintic(origin,v0,sa0,x,target,0.,duration))
            elif closure is None:
                available=stop-origin
                fraction=available/max(end-origin,1e-8)
                if fraction>0.:
                    variants.append(quintic(origin,v0,sa0,stop,target,0.,max(.21,duration*fraction)))
            for long in variants:
                choices.append((long,max(.21,duration*(stop-origin)/max(end-origin,1e-8))
                                if end>stop and closure is None else duration,False,target))
        if closure is not None:
            free=stop-origin
            guessed=2*free/max(v0,.6)
            for time in (duration,guessed*(duration/3.0)):
                if .21<=time<=9.:
                    choices.append((quintic(origin,v0,sa0,stop,0.,0.,time),time,True,0.))
    viable=[]
    seen=set()
    for longitudinal,duration,terminal,target in choices:
        end=float(longitudinal.sum())
        length=end-origin
        if not .02<=length<=stop-origin+1e-8:
            continue
        aim=float(np.interp(end,route_x,route_y))
        gradient=np.interp(end+.5,route_x,route_y)-np.interp(end-.5,route_x,route_y)
        slope=float(np.clip(.65*gradient,-.24,.24))
        end_slopes=(0.,slope) if abs(slope)>.014 and not terminal else (0.,)
        for end_slope in end_slopes:
            center,lo,hi=endpoint_band(obs,end,aim,end_slope)
            for off in OFFSETS[:tier]:
                y=center+off*(hi-center if off>=0. else center-lo)
                key=(tuple(np.round(longitudinal,10)),round(y,9),round(duration,9),round(end_slope,8))
                if key in seen:
                    continue
                seen.add(key)
                result.sampled+=1
                lateral=quintic(state.pose.y,p,a,y,end_slope,0.,length)
                score=trajectory_metrics(longitudinal,lateral,duration,length,origin,route_x,route_y)
                if not np.isfinite(score):
                    continue
                result.dynamics_pass+=1
                cost=score+.045*duration+.18*(ROAD_SPEED-target)**2-.11*length
                if terminal:
                    cost-=.025*length
                viable.append((cost,longitudinal,lateral,duration,terminal,end))
    for _,long,lat,duration,terminal,end in sorted(viable,key=lambda x:x[0]):
        length=end-origin
        path=FrenetPath(origin,length,lat,np.linspace(origin,end,max(2,int(np.ceil(length/.5))+1)))
        result.sweep_checks+=1
        if not path.observed_safe(obs):
            continue
        if not continuous_dynamics(long,lat,duration,length,origin,critical_roots(long,(1,2)),
                                   critical_roots(lat,(1,2,3))):
            continue
        profile=native_speed(path,long,duration)
        commands,reserve,reason=gate(state,obs,path,profile)
        if commands is None:
            result.reason='native_'+reason
            continue
        result.path,result.profile=path,profile
        result.commands,result.reserve=commands,reserve
        result.terminal_stop=terminal
        result.reason='tracking'
        return result
    return result


def warm_werling():
    pos=quartic(0.,4.,0.,4.,0.,1.)
    lat=quintic(0.,0.,0.,0.,0.,0.,4.)
    trajectory_metrics(pos,lat,1.,4.,0.,np.array([0.,4.]),np.zeros(2))
    certify_frenet(0.,4.,lat,0.,4.,0.,np.array([[0.,4.,8.,6.]]))
    continuous_dynamics(pos,lat,1.,4.,0.,critical_roots(pos,(1,2)),critical_roots(lat,(1,2,3)))
