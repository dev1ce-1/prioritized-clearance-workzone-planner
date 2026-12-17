"""Sparse five-section convex planning with common observed sweep verification."""
from dataclasses import dataclass

import clarabel
import numpy as np
import osqp
from scipy import sparse as sp
from scipy.optimize import linprog
from shapely.geometry import MultiPoint, Polygon

from .geometry import BH, BL, BODY, CERT, FRONT, HALF_WIDTH, HARD, OFFSETS, PAD, RADIUS, STEER_MAX, STEER_RATE_MAX, WHEELBASE
from .grid_map import H
from .observed_sweep import path_observed_clearance

PITCH = .5
CURVATURE_LIMIT = np.tan(STEER_MAX)/WHEELBASE
WEIGHTS = (10.,1.,20.,50.)
TOL = 2e-7


@dataclass
class Path:
    stations: np.ndarray
    states: np.ndarray
    jerk: np.ndarray

    def index(self, at):
        return np.clip(np.searchsorted(self.stations,at,side='right')-1,0,len(self.jerk)-1)

    def evaluate(self, at):
        at=np.clip(at,self.stations[0],self.stations[-1])
        i=self.index(at)
        d=at-self.stations[i]
        l,p,a=self.states[i].T
        j=self.jerk[i]
        return l+d*(p+d*(a/2+d*j/6)),p+d*(a+d*j/2),a+d*j,j

    def suffix(self, at):
        if not self.stations[0]-1e-8<=at<self.stations[-1]-1e-6:
            raise ValueError('Outside path suffix')
        i=int(self.index(at))
        l,p,a,_=self.evaluate(at)
        return Path(np.r_[at,self.stations[i+1:]],np.vstack(([l,p,a],self.states[i+1:])),self.jerk[i:])

    def corners(self, at):
        at=np.atleast_1d(at)
        l,p,_,_=self.evaluate(at)
        c=1./np.sqrt(1.+p*p)
        sn=p*c
        return np.stack((at[:,None]+c[:,None]*BODY[:,0]-sn[:,None]*BODY[:,1],
                         l[:,None]+sn[:,None]*BODY[:,0]+c[:,None]*BODY[:,1]),axis=-1)

    def segment_bounds(self):
        a=self.states[:-1,2]
        w=np.diff(self.stations)
        j=self.jerk
        safe_j=np.where(j!=0.,j,1.)
        v=np.clip(-a/safe_j,0.,w)
        p0,p1=self.states[:-1,1],self.states[1:,1]
        pmax=np.maximum(np.maximum(abs(p0),abs(p1)),abs(p0+v*(a+v*j/2)))
        amax=np.maximum(abs(a),abs(self.states[1:,2]))
        first=np.sqrt(1.+pmax*pmax)+RADIUS*amax
        second=amax+RADIUS*(abs(j)+(2*pmax+1.)*amax**2)
        return first,second


@dataclass
class PlanResult:
    path: object
    reason: str
    terminal_stop: bool
    tightening_rounds: int
    z_qp: object = None


@dataclass
class Domain:
    s: np.ndarray
    equal: object
    rhs: np.ndarray
    boundary: object
    floor: np.ndarray
    person: np.ndarray
    ref: np.ndarray
    bound: np.ndarray
    initial_jerk: tuple


def rows_to_sparse(rows,n):
    entries=[(i,j,v) for i,row in enumerate(rows) for j,v in row.items() if v!=0.]
    rr,cc,vv=zip(*entries)
    return sp.csc_matrix((vv,(rr,cc)),shape=(len(rows),n))


def make_domain(observation,start,end):
    if end-start.pose.x < .05:
        raise ValueError('Insufficient forward corridor')
    s=np.r_[np.arange(start.pose.x,end-1e-8,PITCH),end]
    n=len(s)
    p=np.tan(start.pose.yaw)
    a=np.tan(start.steer)/WHEELBASE*(1.+p*p)**1.5
    if abs(a)>CURVATURE_LIMIT+TOL:
        raise ValueError('Current state exceeds linearized curvature domain')
    bounds,labels=observation.section(s[:,None]+OFFSETS[None,:])
    lo=bounds[:,:,0]+HALF_WIDTH+HARD
    hi=bounds[:,:,1]-HALF_WIDTH-HARD
    if np.any(lo>hi+1e-8):
        raise ValueError('No hard-width corridor')
    eq=[{i:1.} for i in range(3)]
    rhs=[start.pose.y,p,a]
    for k,d in enumerate(np.diff(s)):
        root=3*k
        u=3*n+k
        eq.extend([{root:-1.,root+1:-d,root+2:-d*d/2.,root+3:1.,u:-d**3/6.},
                   {root+1:-1.,root+2:-d,root+4:1.,u:-d*d/2.},
                   {root+2:-1.,root+5:1.,u:-d}])
        rhs.extend((0.,0.,0.))
    eq.extend([{3*n-2:1.},{3*n-1:1.}])
    rhs.extend((0.,0.))
    rows=[]
    for k in range(n):
        for d in OFFSETS:
            rows.extend([{3*k:1.,3*k+1:d},{3*k:-1.,3*k+1:-d}])
    want_lo=lo+np.where(labels[:,:,0]==H,BH,BL)
    want_hi=hi-np.where(labels[:,:,1]==H,BH,BL)
    ref=np.where(want_lo<=want_hi,(want_lo+want_hi)/2.,(lo+hi)/2.)
    conflict=want_lo>want_hi
    ref=np.where(conflict&(labels[:,:,1]==H)&(labels[:,:,0]!=H),np.maximum(lo,want_hi),ref)
    ref=np.where(conflict&(labels[:,:,0]==H)&(labels[:,:,1]!=H),np.minimum(hi,want_lo),ref)
    # Continuity of heading and steer alone is insufficient. At the measured
    # speed constrain the new first cubic derivative to the same steer slew.
    x=1.+p*p
    curvature=a/x**1.5
    j_c=3.*p*a*a/x
    scale=WHEELBASE/(x**2.5*(1.+(WHEELBASE*curvature)**2))
    radius=STEER_RATE_MAX/(start.speed*scale) if start.speed>1e-8 else np.inf
    initial_jerk=(j_c-radius,j_c+radius)
    bound=np.full(4*n-1,np.inf)
    bound[2:3*n:3]=CURVATURE_LIMIT
    return Domain(s,rows_to_sparse(eq,4*n-1),np.asarray(rhs),rows_to_sparse(rows,4*n-1),
                  np.stack((lo,-hi),axis=2).ravel(),(labels==H).ravel(),ref.mean(1),bound,initial_jerk)


def padded(a,nextra):
    return sp.hstack((a,sp.csc_matrix((a.shape[0],nextra))),format='csc')


def lp_priority(d,hard,method):
    n=len(d.bound)
    nh=int(d.person.sum())
    if not nh:
        return 0.
    size=1 if method=='Ours' else nh
    e=sp.csc_matrix(np.ones((nh,1))) if size==1 else sp.eye(nh,format='csc')
    a=sp.vstack((padded(d.boundary,size),sp.hstack((d.boundary[d.person],e))),format='csc')
    u=np.r_[hard,d.floor[d.person]+BH]
    b=[(-x,x) if np.isfinite(x) else (None,None) for x in d.bound]+[(0.,None)]*size
    b[3*len(d.s)]=tuple(v if np.isfinite(v) else None for v in d.initial_jerk)
    result=linprog(np.r_[np.zeros(n),np.full(size,1. if method=='Ours' else PITCH)],
                    A_ub=-a,b_ub=-u,A_eq=padded(d.equal,size),b_eq=d.rhs,bounds=b,
                    method='highs',options={'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9})
    if not result.success:
        raise ValueError('priority_lp_'+str(result.status))
    return float(result.fun)


def convex_qp(diag,q,a,lower,upper,accept=None):
    p=sp.triu(diag,format='csc') if sp.issparse(diag) else sp.diags(diag,format='csc')
    def verify(x):
        if x is None or not np.isfinite(x).all():
            return False
        actual=a @ x
        return (max(np.max(lower-actual),np.max(actual-upper))<=TOL and
                (accept is None or accept(np.asarray(x))))

    def try_osqp():
        qp=osqp.OSQP()
        qp.setup(P=p,q=q,A=a,l=lower,u=upper,verbose=False,eps_abs=1e-8,eps_rel=1e-8,
                 max_iter=1600,polishing=False)
        result=qp.solve(raise_error=False)
        return result.x if result.info.status_val==1 and verify(result.x) else None

    # The sparse path QP frequently hits OSQP's iteration cap before a second
    # full solve. Use the direct cone solver first for all path methods.
    if accept is None:
        first=try_osqp()
        if first is not None:
            return first,'osqp'
    eq=lower==upper
    ab=np.isfinite(upper)&~eq
    bb=np.isfinite(lower)&~eq
    aa=sp.vstack((a[eq],a[ab],-a[bb]),format='csc')
    rhs=np.r_[lower[eq],upper[ab],-lower[bb]]
    cones=[clarabel.ZeroConeT(int(eq.sum())),clarabel.NonnegativeConeT(int(ab.sum()+bb.sum()))]
    attempts=[]
    for equilibrate,tolerance in ((True,1e-9),(False,1e-8)):
        settings=clarabel.DefaultSettings()
        settings.verbose=False
        settings.equilibrate_enable=equilibrate
        settings.tol_gap_abs=settings.tol_gap_rel=settings.tol_feas=tolerance
        opt=clarabel.DefaultSolver(p,q,aa,rhs,cones,settings).solve()
        status=str(opt.status)
        if status=='Solved' and verify(opt.x):
            return np.asarray(opt.x),'clarabel'
        attempts.append(status if status!='Solved' else 'independent_residual')
        if status=='PrimalInfeasible':
            raise ValueError('qp_'+status)
    if accept is not None:
        fallback=try_osqp()
        if fallback is not None:
            return fallback,'osqp'
    raise ValueError('qp_'+'_'.join(attempts))


def solve_path(d,hard,method,parameter):
    n=len(d.bound)
    ns=len(d.s)
    wL,w1,w2,w3=WEIGHTS
    z=lp_priority(d,hard,method) if method in ('Ours','Stage1-Sum') else None
    ordinary=np.ones(len(d.floor),bool) if method=='B4' else ~d.person
    nl=int(ordinary.sum()) if method!='B3' else 0
    nh=int(d.person.sum()) if method=='Stage1-Sum' else 0
    size=n+nl+nh
    diag=np.zeros(size)
    diag[1:3*ns:3]=2*w1
    diag[2:3*ns:3]=2*w2
    diag[3*ns:n]=2*w3
    diag[n:n+nl]=2*wL
    q=np.zeros(size)
    if method=='B3':
        diag[:3*ns:3]=2*parameter
        q[:3*ns:3]=-2*parameter*d.ref
    finite=np.flatnonzero(np.isfinite(d.bound))
    finite=np.r_[finite,3*ns]
    boxes=sp.csc_matrix((np.ones(len(finite)),(np.arange(len(finite)),finite)),shape=(len(finite),n))
    matrices=[padded(d.equal,nl+nh),padded(d.boundary,nl+nh),padded(boxes,nl+nh)]
    lower=list(np.r_[d.rhs,hard,-d.bound[finite[:-1]],d.initial_jerk[0]])
    upper=list(np.r_[d.rhs,np.full(len(hard),np.inf),d.bound[finite[:-1]],d.initial_jerk[1]])
    if nl:
        target=parameter if method=='B4' else BL
        matrices.extend((sp.hstack((d.boundary[ordinary],sp.eye(nl),sp.csc_matrix((nl,nh)))),
                         sp.hstack((sp.csc_matrix((nl,n)),sp.eye(nl),sp.csc_matrix((nl,nh))))))
        lower.extend(np.r_[d.floor[ordinary]+target,np.zeros(nl)])
        upper.extend(np.r_[np.full(nl,np.inf),np.full(nl,target)])
    if method=='Ours' and d.person.any():
        matrices.append(padded(d.boundary[d.person],nl))
        lower.extend(d.floor[d.person]+BH-z-parameter)
        upper.extend(np.full(d.person.sum(),np.inf))
    if nh:
        matrices.extend((sp.hstack((d.boundary[d.person],sp.csc_matrix((nh,nl)),sp.eye(nh))),
                         sp.hstack((sp.csc_matrix((nh,n+nl)),sp.eye(nh))),
                         sp.csc_matrix(np.r_[np.zeros(n+nl),np.full(nh,PITCH)][None,:])))
        lower.extend(np.r_[d.floor[d.person]+BH,np.zeros(nh),-np.inf])
        upper.extend(np.r_[np.full(2*nh,np.inf),z+parameter])
    matrix=sp.vstack(matrices,format='csc')
    lb,ub=np.asarray(lower),np.asarray(upper)

    def reconstruct(candidate):
        jerk=candidate[3*ns:n]
        states=candidate[:3*ns].reshape(-1,3).copy()
        states[0]=d.rhs[:3]
        for k,(t,j) in enumerate(zip(np.diff(d.s),jerk)):
            l,p,a=states[k]
            states[k+1]=[l+t*(p+t*(a/2+t*j/6)),p+t*(a+t*j/2),a+t*j]
        return states,jerk

    def verify_reconstruction(candidate):
        states,jerk=reconstruct(candidate)
        corrected=np.r_[states.ravel(),jerk,candidate[n:]]
        actual=matrix @ corrected
        return (np.max(np.abs(corrected-candidate))<=TOL and
                max(np.max(lb-actual),np.max(actual-ub))<=TOL)

    x,solver=convex_qp(diag,q,matrix,lb,ub,verify_reconstruction)
    states,jerk=reconstruct(x)
    exact=np.r_[states.ravel(),jerk]
    d_j = d.boundary @ exact - d.floor
    z_real=max(0.,BH-float(d_j[d.person].min())) if d.person.any() else 0.
    return Path(d.s,states,jerk),z_real,solver


def polygon_distances(points,geoms):
    poly=Polygon(points)
    return np.array([poly.distance(g) if not g.is_empty else np.inf for g in geoms])


def path_clearance(path,geoms,stationwise=True):
    """Certify per-station or global minima using exact poses and conservative swept hulls."""
    pieces=len(path.jerk)
    fracs=np.linspace(0.,1.,7)
    widths=np.diff(path.stations)
    samples=np.r_[(path.stations[:-1,None]+widths[:,None]*fracs[:-1]).ravel(),path.stations[-1]]
    owner=np.repeat(np.arange(pieces),6)+np.tile([0,0,0,1,1,1],pieces) if stationwise else np.zeros(6*pieces,dtype=int)
    first,second=path.segment_bounds()
    body=path.corners(samples)
    distances=np.array([polygon_distances(b,geoms) for b in body])
    high=np.full(((pieces+1 if stationwise else 1),len(geoms)),np.inf)
    low=high.copy()
    np.minimum.at(high,owner,np.minimum(distances[:-1],distances[1:]))
    for i,k in enumerate(owner):
        piece=i//6
        a,b=samples[i],samples[i+1]
        proxy=np.maximum(0.,np.minimum(distances[i],distances[i+1])-first[piece]*(b-a)/2.-PAD)
        target=np.minimum(high[k],HARD) if stationwise else high[k]
        if np.all(proxy >= target-CERT):
            low[k]=np.minimum(low[k],proxy)
            continue
        pending=[(a,body[i],b,body[i+1],0)]
        while pending:
            a,p,b,q,depth=pending.pop()
            hull=MultiPoint(np.vstack((p,q))).convex_hull
            bound=np.array([max(0.,hull.distance(g)-second[piece]*(b-a)**2/8.-PAD)
                            if not g.is_empty else np.inf for g in geoms])
            target=np.minimum(high[k],HARD) if stationwise else high[k]
            if depth>=12 or np.all(bound>=target-CERT):
                low[k]=np.minimum(low[k],bound)
                continue
            c=(a+b)/2.
            r=path.corners(c)[0]
            high[k]=np.minimum(high[k],polygon_distances(r,geoms))
            pending.extend(((a,p,c,r,depth+1),(c,r,b,q,depth+1)))
    return low,high


def plan_path(observation,state,method,parameter,goal=60.,max_rounds=2):
    closure=observation.first_closure(state.pose.x,goal+FRONT)
    end=goal if closure is None else min(goal,closure-FRONT-HARD-.06)
    try:
        d=make_domain(observation,state,end)
    except ValueError as e:
        return PlanResult(None,str(e),closure is not None,0)
    offsets=np.zeros((len(d.s),2))
    for rounds in range(max_rounds+1):
        hard=d.floor+np.repeat(offsets[:,None,:],len(OFFSETS),axis=1).ravel()
        try:
            path,z,_=solve_path(d,hard,method,parameter)
        except ValueError as e:
            return PlanResult(None,str(e),closure is not None,rounds)
        lo,hi=path_observed_clearance(path,observation)
        if np.min(lo)>=HARD-CERT:
            return PlanResult(path,'verified',closure is not None,rounds,z)
        if rounds==max_rounds:
            break
        active=lo<HARD-CERT
        add=np.where(active,HARD-lo+.005,0.)
        expanded=add.copy()
        expanded[:-1]=np.maximum(expanded[:-1],add[1:])
        expanded[1:]=np.maximum(expanded[1:],add[:-1])
        offsets+=expanded
    return PlanResult(None,'observed_swept_hard_clearance',closure is not None,max_rounds)
