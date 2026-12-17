"""Run the development freeze and the fixed S2/S3 supplement on CPU."""
import argparse
import csv
import gzip
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0,str(ROOT))

import numpy as np

from scripts.run_anchors import load_layouts, save_csv
from scripts.run_s2_s3_s4 import FROZEN, PROTOCOL, load_frozen, relabel, run_group, stable_hash
from scripts.benchmark_analysis import avg, interpolate, ok, read, semantic_analysis, trajectory_data
from src.geometry import Pose, State
from src.grid_map import rasterize
from src.observed_sweep import warm_kernels
from src.path_planners import make_domain

OUT=ROOT/'outputs/supplement'
FINAL=ROOT/'outputs/benchmark'
STAGE_SUM='Stage1-Sum'
EFFECTIVE='B3_eff'
DEADBAND=.01
RULE=dict(
    candidates='Only the frozen interior weights 0.1 through 3.1622776601683795 are candidates',
    semantic='At least 3 of 6 paired gates reverse around B4; mean directed response >=2 cm',
    smooth='All 6 trials succeed; no uncertified brakes, no steer reversals less than 0.4 s apart '
           'after a 0.015 rad deadband; maximum trial lateral jerk RMS <=2 m/s^3',
    ranking='More correctly directed flips, larger directed response, lower maximum lateral jerk, lower weight',
    fallback='Highest number of successes, then fewer rapid reversals, fewer uncertified '
             'brakes, less maximum lateral jerk, more directed flips, larger directed response, lower weight',
)


def weight_point(w):
    return f'B3 {w:.12g}'


def quick_steer_reversals(data):
    counts={}
    for key,trace in data.items():
        steer=np.asarray(trace)
        nonzero=np.flatnonzero(abs(steer[:,1])>=.015)
        signs=np.sign(steer[nonzero,1])
        changes=steer[nonzero[1:][np.diff(signs)!=0],0]
        counts[key]=int(np.sum(np.diff(changes)<.4-1e-9))
    return counts


def development(out,config,workers):
    if (out/'b3_eff_frozen.json').exists():
        raise FileExistsError('B3_eff was already frozen; use stage test or analyse')
    scan=config['B3']['curve']
    layouts=load_layouts()
    dev=[layouts[k] for k in config['selection_protocol']['development_layouts']]
    variants=('original','swapped','both_L','both_H')
    (out/'b3_eff_selection_rule.json').write_text(json.dumps(RULE,indent=2))
    tasks=[('development',v,relabel(layout,v),'B4 0.2','B4',.2,None)
           for layout in dev for v in variants]
    tasks.extend(('development',v,relabel(layout,v),weight_point(w),'B3',w,None)
                 for layout in dev for v in ('original','swapped') for w in scan)
    run_group('development',tasks,out,workers)
    rows=read(out/'development_trials.csv')
    trajectory=trajectory_data(out/'development_trace50hz.csv.gz')
    response,_=semantic_analysis(rows,trajectory,dev,DEADBAND,tuple(map(weight_point,scan)))
    steer=defaultdict(list)
    with gzip.open(out/'development_trace50hz.csv.gz','rt',newline='') as f:
        for r in csv.DictReader(f):
            steer[r['base_id'],r['point'],r['variant']].append((float(r['t_s']),float(r['steer_rad'])))
    switches=quick_steer_reversals(steer)

    reference=[]
    initial=State(Pose(0.,0.,0.),4.,0.)
    for layout in dev:
        domains=[make_domain(rasterize(relabel(layout,v),.1,(0.,0.)),initial,60.)
                 for v in ('original','swapped')]
        a,b=domains
        for i,g in enumerate(layout['gates'],1):
            x=np.linspace(g['s_start_m'],g['s_end_m'],31)
            away=-1. if g['left_tag']=='H' else 1.
            shift=away*(np.interp(x,a.s,a.ref)-np.interp(x,b.s,b.ref))
            reference.append(dict(base_id=layout['name'],gate=i,mean_directed_reference_change_cm=100*shift.mean()))
    save_csv(out/'b3_reference_by_gate.csv',reference)

    candidate_weights=scan[2:6]
    summary=[]
    for w in scan:
        point=weight_point(w)
        rr=[r for r in rows if r['point']==point]
        gg=[g for g in response if g['point']==point and g['triple_success']]
        decisive=[g for g in gg if g['decisive']]
        flipped=[g for g in decisive if g['flipped']]
        directed=sum(g['away_of_original_H_difference_m']>0 for g in flipped)
        change=avg([100*g['away_of_original_H_difference_m'] for g in gg])
        success=sum(map(ok,rr))
        unverified=sum(int(r['unverified_brake_cycles']) for r in rr)
        rapid=sum(n for (_,p,_),n in switches.items() if p==point)
        lat=max(float(r['jerk_lat_rms']) for r in rr)
        semantic_ok=(directed>=3 and change is not None and change>=2.)
        smooth_ok=success==6 and unverified==rapid==0 and lat<=2.
        hard=sum(r['hard_intrusion']=='True' for r in rr)
        orig=[r for r in rr if r['variant']=='original' and ok(r)]
        summary.append(dict(weight=w,candidate=w in candidate_weights,success=success,trials=len(rr),hard_intrusions=hard,
                            decisive_gates=len(decisive),flipped_gates=len(flipped),directed_flips=directed,
                            directed_mean_cm=change,max_lateral_jerk_rms=lat,rapid_steer_reversals=rapid,
                            uncertified_emergency=unverified,emergency=sum(int(r['emergency_brake_count']) for r in rr),
                            original_mean_D_H_cm=avg([float(r['D_H_exec_cm']) for r in orig]),
                            original_mean_passage_s=avg([float(r['passage_s']) for r in orig]),
                            semantic_ok=semantic_ok,smooth_ok=smooth_ok))
    candidates=[r for r in summary if r['candidate']]
    meets=[r for r in candidates if r['semantic_ok'] and r['smooth_ok']]
    if meets:
        selected=min(meets,key=lambda r:(-r['directed_flips'],-r['directed_mean_cm'],
                                        r['max_lateral_jerk_rms'],r['weight']))
    else:
        selected=min(candidates,key=lambda r:(-r['success'],r['rapid_steer_reversals'],r['uncertified_emergency'],
                                              r['max_lateral_jerk_rms'],-r['directed_flips'],
                                              -(r['directed_mean_cm'] if r['directed_mean_cm'] is not None else -np.inf),
                                              r['weight']))
    record=dict(weight=selected['weight'],qualified=bool(meets),selected=selected,selection_rule=RULE,
                development_layouts=[x['name'] for x in dev],frozen_sha256=stable_hash(FROZEN),
                development_summary_sha256=None)
    save_csv(out/'b3_development_scan.csv',summary)
    save_csv(out/'b3_development_gates.csv',response)
    record['development_summary_sha256']=stable_hash(out/'b3_development_scan.csv')
    (out/'b3_eff_frozen.json').write_text(json.dumps(record,indent=2))
    print('B3_eff frozen from development only:',json.dumps(record),flush=True)


def test_points(out,config,workers):
    selected=json.loads((out/'b3_eff_frozen.json').read_text())
    if (selected['frozen_sha256']!=stable_hash(FROZEN) or
            selected['development_summary_sha256']!=stable_hash(out/'b3_development_scan.csv')):
        raise RuntimeError('Development freeze changed')
    if selected['weight'] not in config['B3']['curve']:
        raise RuntimeError('Development-selected weight is outside the frozen scan')
    layout_file=FINAL/'test_layouts.json'
    layouts=json.loads(layout_file.read_text())
    protocol=json.loads(PROTOCOL.read_text())
    cases,blocked=layouts['passable'],layouts['blocked']
    assert len(cases)==100 and len(blocked)==10
    points=((STAGE_SUM,STAGE_SUM,0.),(EFFECTIVE,'B3',selected['weight']))
    s2=[(family,'clean',layout,*point,None)
        for family,cohort in [('s2_passable',cases),('s2_blocked',blocked)]
        for layout in cohort for point in points]
    s3=[('s3',v,relabel(layout,v),*points[1],None)
        for layout in cases[slice(*protocol['s3_slice'])]
        for v in ('original','swapped','both_L','both_H')]
    (out/'test_binding.json').write_text(json.dumps(dict(
        layouts_sha256=stable_hash(layout_file),frozen_sha256=stable_hash(FROZEN),
        development_freeze_sha256=stable_hash(out/'b3_eff_frozen.json'),
        s2_cases=len(s2),s3_cases=len(s3),s3_slice=protocol['s3_slice']),indent=2))
    run_group('s2',s2,out,workers)
    run_group('s3',s3,out,workers)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--stage',choices=('development','test','analyse'),required=True)
    p.add_argument('--workers',type=int,default=14)
    args=p.parse_args()
    config=load_frozen()
    workers=min(max(1,args.workers),len(os.sched_getaffinity(0)))
    OUT.mkdir(parents=True,exist_ok=True)
    if args.stage!='analyse':
        warm_kernels()
    if args.stage=='development':
        development(OUT,config,workers)
    elif args.stage=='test':
        test_points(OUT,config,workers)
    else:
        from scripts.supplement_analysis import analyse
        analyse(OUT,FINAL,config,json.loads(PROTOCOL.read_text()),workers)


if __name__=='__main__':
    main()
