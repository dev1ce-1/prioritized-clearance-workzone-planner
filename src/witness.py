"""Independent truth-only admission checks for the randomized cohort."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from shapely.geometry import Polygon

from .geometry import FRONT, HARD, RADIUS, REAR, STEER_MAX, WHEELBASE, Pose, sweep_curve, truth_polygons
from .werling_planner import FrenetPath, certify_frenet, coefficients_bound, quintic

LABELS=('H','L')
NODES,WEIGHTS=np.polynomial.legendre.leggauss(8)


def box(x0,x1,y0,y1,side,tag,gate):
    return dict(vertices=[[x0,y0],[x1,y0],[x1,y1],[x0,y1]],side=side,tag=tag,gate=gate)


def walls():
    return [box(0.,60.,-5.,-4.,'right','L',None),
            box(0.,60.,4.,5.,'left','L',None)]


def sample_layout(rng,protocol,name):
    widths=rng.uniform(*protocol['width_m'],size=2)
    offset=float(rng.uniform(*protocol['offset_m']))
    direction=rng.choice((-1.,1.))
    midpoint=float(rng.uniform(*protocol['common_lateral_shift_m']))
    centers=(midpoint-direction*offset/2,midpoint+direction*offset/2)
    gap=float(rng.uniform(*protocol['gap_m']))
    start=float(rng.uniform(*protocol['first_gate_start_m']))
    enforce_opposite=bool(rng.integers(0,2))
    hs=[int(rng.integers(0,2))]
    hs.append(1-hs[0] if enforce_opposite else int(rng.integers(0,2)))
    gate_len=protocol['gate_length_m']
    geometry=dict(name=name,road_right_y_m=-4.,road_left_y_m=4.,gates=[],obstacles=walls())
    for i,(g,c,h) in enumerate(zip(widths,centers,hs)):
        a=start+i*(gate_len+gap)
        b=a+gate_len
        low,high=float(c-g/2),float(c+g/2)
        tag_left,tag_right=LABELS[h],LABELS[1-h]
        geometry['gates'].append(dict(s_start_m=a,s_end_m=b,right_y_m=low,left_y_m=high,
                                      left_tag=tag_left,right_tag=tag_right))
        geometry['obstacles'].extend([box(a,b,-4.,low,'right',tag_right,i+1),
                                      box(a,b,high,4.,'left',tag_left,i+1)])
    metadata=dict(base_id=name,G1_m=float(widths[0]),G2_m=float(widths[1]),offset_m=offset,gap_m=gap,
                  c1_m=float(centers[0]),c2_m=float(centers[1]),gate1_start_m=start,
                  label_draw='fixed_opposite' if enforce_opposite else 'independent',
                  opposite_H=hs[0]!=hs[1],
                  asymmetric_opposite_H=hs[0]!=hs[1] and abs(widths[0]-widths[1])>=protocol['asymmetry_threshold_m'],
                  second_narrower=widths[1]<widths[0])
    return geometry,metadata


def closure_layout(rng,i):
    a=float(rng.uniform(23.5,38.5))
    b=a+6.
    return dict(name=f'blocked_{i:02d}',blocked=True,road_left_y_m=4.,road_right_y_m=-4.,
                gates=[],obstacles=[*walls(),box(a,b,-4.,4.,'blocked','L',None)])


def segment(a,b,ya,yb):
    c=quintic(ya,0.,0.,yb,0.,0.,b-a)
    return FrenetPath(a,b-a,c,np.array([a,b]))


def pose_at(part,s):
    y,p,_,_=part.evaluate(s)
    return Pose(float(s),float(y),float(np.arctan(p)))


def derivative_bounds(part):
    return [coefficients_bound(part.coefficients,k,part.length) for k in (1,2,3)]


def motion_bounds(part):
    p,a,j=derivative_bounds(part)
    # These inequalities are conservative for every point in the quintic.
    # d(delta)/d(arc) <= L*(|y'''|+3*|y'|*|y''|^2).
    second=a+RADIUS*(j+(2*p+1.)*a*a)
    return p,a,j,second


def fast_certified(part,bound,expanded_rects):
    return certify_frenet(part.origin,part.length,part.coefficients,part.stations[0],
                          part.stations[-1],bound[-1],expanded_rects)


def exact_truth_min(parts,bounds,truth):
    lower,upper=np.inf,np.inf
    for p,q in zip(parts,bounds):
        n=max(1,int(np.ceil(p.length/.35)))
        distances=np.linspace(p.stations[0],p.stations[-1],n+1)
        for a,b in zip(distances[:-1],distances[1:]):
            d=sweep_curve(lambda s:pose_at(p,a+s),b-a,q[-1],truth,tol=1e-5)
            lower=min(lower,d.lower)
            upper=min(upper,d.upper)
            if lower < HARD:
                return lower,upper
    return lower,upper


def speed_witness(parts,bounds,v0):
    # Independent conservative arc caps with both braking and acceleration
    # reachability. Exact bounds on every spatial polynomial piece.
    caps=[]
    x=[0.]
    for part,(p,a,j,_) in zip(parts,bounds):
        cap=min(6.**2,2./max(a,1e-14),(.60/(2.8*max(j+3*p*a*a,1e-14)))**2)
        n=max(1,int(np.ceil(part.length/.2)))
        s=np.linspace(part.stations[0],part.stations[-1],n+1)
        step=np.diff(s)/2
        # Lower arc bound (at least ds) is used for acceleration feasibility.
        # Arc upper bound is used for deadline verification.
        for k in range(n):
            x.append(x[-1]+2*step[k])
            caps.append(cap)
    spacing=np.diff(x)
    cap=np.minimum(np.r_[np.inf,caps],np.r_[caps,np.inf])
    for i in range(len(cap)-2,-1,-1):
        cap[i]=min(cap[i],cap[i+1]+6.*spacing[i])
    if cap[0]<v0*v0-1e-9:
        return None
    cap[0]=v0*v0
    for i,d in enumerate(spacing):
        cap[i+1]=min(cap[i+1],cap[i]+4.*d)
    v=np.sqrt(cap)
    if np.min(v)<=0.:
        return None
    time_upper=0.
    arc=[0.]
    k=0
    for part,(slope,_,_,_) in zip(parts,bounds):
        n=max(1,int(np.ceil(part.length/.2)))
        s=np.linspace(part.stations[0],part.stations[-1],n+1)
        d=np.diff(s)/2
        sample=(s[:-1,None]+d[:,None]*(NODES+1)).ravel()
        _,p,_,_=part.evaluate(sample)
        dx=d*(np.sqrt(1+p*p).reshape(n,len(NODES)) @ WEIGHTS)
        for w,upper in zip(dx,np.diff(s)*np.sqrt(1.+slope*slope)):
            arc.append(arc[-1]+float(w))
            time_upper+=2.*upper/(v[k]+v[k+1])
            k+=1
    return x,arc,v.tolist(),float(time_upper)


def find_witness(layout,protocol):
    raw=np.array([Polygon(x['vertices']).bounds for x in layout['obstacles']])
    pad=protocol['witness']['precheck_padding_m']
    enlarged=raw+np.array([-pad,-pad,pad,pad])
    g1,g2=layout['gates']
    center=[(g['right_y_m']+g['left_y_m'])/2 for g in (g1,g2)]
    room=[(g['left_y_m']-g['right_y_m'])/2-.9-HARD for g in (g1,g2)]
    sign=np.sign(center[1]-center[0])
    start,end=g1['s_start_m']-4.05,g2['s_end_m']+1.55
    truth,_=truth_polygons(layout)
    cap=np.tan(STEER_MAX)/WHEELBASE
    for inward_fraction in (.55,.76,.3,0.):
        y1,y2=[a+b*c*inward_fraction for a,b,c in zip(center,(sign,-sign),room)]
        head=[segment(0.,1.,0.,0.),segment(1.,start,0.,y1)]
        tail=[segment(end,end+8.5,y2,0.),segment(end+8.5,60.,0.,0.)] if end+8.5<60. else [
            segment(end,60.,y2,0.)]
        hb,tb=([motion_bounds(p) for p in z] for z in (head,tail))
        if not all(q[1]<=cap and fast_certified(p,q,enlarged) for p,q in zip(head+tail,hb+tb)):
            continue
        for extra_begin,extra_end in (
            (-.55,-2.00),(-1.10,-2.00),(-1.45,-1.6),(-.25,-2.55),(.05,-3.00),
            (-.75,-1.35),(-1.60,-.85),(-.80,-.80),(-.35,-1.45),
            (-1.25,-2.65),(-1.85,-1.4),(-2.1,-.65)):
            a=g1['s_end_m']+extra_begin
            b=g2['s_start_m']+extra_end
            middle=[segment(start,a,y1,y1),segment(a,b,y1,y2),segment(b,end,y2,y2)]
            mb=[motion_bounds(p) for p in middle]
            if not all(q[1]<=cap and fast_certified(p,q,enlarged) for p,q in zip(middle,mb)):
                continue
            pieces,bounds=head+middle+tail,hb+mb+tb
            speed=speed_witness(pieces,bounds,protocol['witness']['initial_speed_mps'])
            if speed is None or speed[3]>protocol['witness']['maximum_time_s']:
                continue
            lo,hi=exact_truth_min(pieces,bounds,truth)
            if lo>=protocol['witness']['strict_minimum_clearance_m']:
                return dict(minimum_truth_clearance_lower_m=lo,minimum_truth_clearance_upper_m=hi,
                            curvature_upper_per_m=max(q[1] for q in bounds),
                            passage_upper_s=speed[3],reference_stations=speed[0],
                            approximate_arclength_m=speed[1],speed_mps=speed[2],
                            pieces=[dict(s0=p.origin,length=p.length,lateral_coefficients=p.coefficients.tolist())
                                    for p in pieces])
    return None


def make_data(protocol,output):
    rng=np.random.default_rng(protocol['s2_seed'])
    accepted,witnesses,draws=[],[],[]
    count=protocol['paired_layouts']
    for i in range(12000):
        layout,meta=sample_layout(rng,protocol,f'S2_{len(accepted):03d}')
        proof=find_witness(layout,protocol)
        draws.append({**meta,'draw_index':i,'accepted':proof is not None})
        if proof is None:
            continue
        accepted.append(layout)
        witnesses.append({'base_id':meta['base_id'],**proof})
        if len(accepted)%20==0:
            print('WITNESS',len(accepted),'after',i+1,'draws',flush=True)
        if len(accepted)==count:
            break
    if len(accepted)!=count:
        raise RuntimeError('Generator did not obtain the frozen number of admitted layouts')
    closed_rng=np.random.default_rng(protocol['closed_seed'])
    closures=[closure_layout(closed_rng,i) for i in range(protocol['closed_anchors'])]
    with (output/'s2_sampling_ledger.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(draws[0]))
        w.writeheader()
        w.writerows(draws)
    (output/'test_layouts.json').write_text(json.dumps({'passable':accepted,'blocked':closures},indent=2))
    # This separate file is never opened by the benchmark planner.
    (output/'witness_only.json').write_text(json.dumps(witnesses,indent=2))
    return accepted,closures
