"""Development freeze, S1 sweep, factorial, and native-speed experiment."""
import argparse
import copy
import csv
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0,str(ROOT))

import numpy as np
from src.closed_loop import SIM_DT, simulate
from src.geometry import BH, HARD, Pose, State, WHEELBASE, truth_polygons
from src.grid_map import rasterize
from src.observed_sweep import warm_kernels
from src.path_planners import path_clearance, plan_path
from src.speed_planner import ACCEL, BRAKE, LAT_LIMIT, ROAD_SPEED, limit_components, solve_speed
from src.werling_planner import BUDGETS, DURATIONS, OFFSETS, TARGET_SPEEDS, warm_werling
from scripts.run_anchors import load_layouts, save_csv

GAPS=(6,7,8,9,10,12,16,20)
FACTORIAL_GAPS=(7,8,9,10,12,16)
DEV=('L2','L2_gap_9','L1')
WEIGHT_SCAN=tuple(float(x) for x in np.logspace(-2.,2.,9))
FROZEN=ROOT/'configs/frozen.json'
MARGINS={
    'primary_success_noninferiority_percentage_points':5.0,
    'paired_passage_time_equivalence_seconds':.5,
    'paired_personnel_deficit_equivalence_cm':2.,
    'meaningful_personnel_deficit_reduction_strictly_above_cm':2.,
    'interval_level':.95,
    'runtime_p95_limit_ms':200.,
}


def gap_layout(base,gap):
    layout=copy.deepcopy(base)
    layout['name']=f'L2_gap_{gap}'
    shift=gap-7
    for obs in layout['obstacles']:
        if obs['gate']==2:
            obs['vertices']=[[x+shift,y] for x,y in obs['vertices']]
    layout['gates'][1]['s_start_m']+=shift
    layout['gates'][1]['s_end_m']+=shift
    return layout


def controls(layouts):
    first=copy.deepcopy(layouts['L2'])
    first['name']='S1_single_gate'
    first['obstacles']=[x for x in first['obstacles'] if x['gate']!=2]
    first['gates']=first['gates'][:1]
    same=gap_layout(layouts['L2'],20)
    same['name']='S1_far_same_side'
    for x in same['obstacles']:
        if x['gate']==2:
            x['tag']='H' if x['side']=='left' else 'L'
    same['gates'][1].update(left_tag='H',right_tag='L')
    return first,layouts['L5'],same


def check_trace(tr):
    t=np.asarray([x['t_s'] for x in tr])
    s=np.asarray([x['speed_mps'] for x in tr])
    d=np.asarray([x['steer_rad'] for x in tr])
    a=np.diff(np.r_[4.,s])/SIM_DT
    slope=np.diff(np.r_[0.,d])/SIM_DT
    ay=np.maximum(np.r_[4.,s[:-1]],s)**2*abs(np.tan(d)/WHEELBASE)
    np.testing.assert_allclose(np.diff(np.r_[0.,t]),SIM_DT,atol=1e-12)
    if (np.max(s)>6.+1e-6 or np.max(abs(d))>.55+1e-6 or np.max(abs(slope))>.60+1e-6 or
            np.max(a)>2.+1e-6 or np.min(a)< -3.-1e-6 or np.max(ay)>2.+1e-6):
        raise RuntimeError('Executed physical limit violation')
    return dict(max_exec_speed=max(s),max_exec_steer=max(abs(d)),max_exec_steer_rate=max(abs(slope)),
                max_exec_accel=max(a),min_exec_accel=min(a),max_exec_lateral_accel=max(ay))


def run_case(task):
    family,gap,layout,method,p,h=task
    start=time.process_time()
    obs=rasterize(layout,.1,(0.,0.))
    sim=simulate(layout,obs,method,p,lookahead_m=h)
    tags=dict(family=family,gap_m=gap)
    ident=dict(**tags,layout=layout['name'],method=method,parameter=p,lookahead_m=h)
    summary={**tags,**sim.summary,**check_trace(sim.trace),'cpu_s':time.process_time()-start}
    replans=[{**ident,**r} for r in sim.replan_log]
    poses=[{**ident,**r} for r in sim.trace]
    return summary,replans,poses


def run_trials(tasks,workers,out,tag):
    summaries,plans,poses=[],[],[]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for x,p,t in pool.map(run_case,tasks):
            summaries.append(x)
            plans.extend(p)
            poses.extend(t)
            print(tag,x['layout'],x['method'],x['parameter'],x['lookahead_m'],
                  x['status'],round(x['P95_ms'],2),flush=True)
    save_csv(out/(tag+'.csv'),summaries)
    save_csv(out/(tag+'_replans.csv'),plans)
    save_csv(out/(tag+'_trace50hz.csv'),poses)
    return summaries,plans


def effective_outcome(x):
    return x['primary_success'] if isinstance(x['primary_success'],bool) else x['primary_success']=='True'


def stable(x,y):
    if x['status']!=y['status']:
        return False
    if not effective_outcome(x):
        return True
    return (abs(x['D_H_exec_cm']-y['D_H_exec_cm'])<=2. and
            abs(x['passage_s']-y['passage_s'])<=.5)


def freeze(layouts,workers,out):
    frozen_policy=dict(
        development_layouts=list(DEV),trials_per_layout_and_point=1,
        B1_budget_tiers=list(BUDGETS),B3_weight_scan=list(WEIGHT_SCAN),
        B1_rule=('Choose the smallest budget with best success count, P95 <= 200 ms per '
                 'development trial, and same per-layout status as all denser budgets, '
                 'within 2 cm and 0.5 s on joint successes. If no pairwise plateau, use '
                 'the densest 200 ms tier among the best success count and flag no plateau.'),
        B3_rule=('Maximize primary successes, then minimize mean D_H on successes, '
                 'then minimize mean time and select the smaller tracking ratio for ties.'),
        margin_definitions=MARGINS)
    (out/'preregistered_selection.json').write_text(json.dumps(frozen_policy,indent=2))
    tasks=[('development',None,layouts[name],'B1',b,60.) for name in DEV for b in BUDGETS]
    tasks.extend(('development',None,layouts[name],'B3',w,60.) for name in DEV for w in WEIGHT_SCAN)
    rows,_=run_trials(tasks,workers,out,'development')
    b1=[r for r in rows if r['method']=='B1']
    b3=[r for r in rows if r['method']=='B3']
    save_csv(out/'b1_budget.csv',b1)
    save_csv(out/'b3_development_weights.csv',b3)
    score={b:[x for x in b1 if x['parameter']==b] for b in BUDGETS}
    best_n=max(sum(effective_outcome(r) for r in x) for x in score.values())
    latency=[b for b,v in score.items() if sum(effective_outcome(r) for r in v)==best_n
             and max(r['P95_ms'] for r in v)<200.]
    plateau=[b for b in latency if b!=BUDGETS[-1] and
             all(stable(x,y) for dense in BUDGETS if dense>b for x,y in zip(score[b],score[dense]))]
    if not latency:
        # Preserve the best measured candidate set and expose a failed time gate.
        latency=[b for b,v in score.items() if sum(effective_outcome(r) for r in v)==best_n]
        timing_ok=False
    else:
        timing_ok=True
    budget=min(plateau) if plateau else max(latency)
    scores={}
    for w in WEIGHT_SCAN:
        values=[x for x in b3 if x['parameter']==w and effective_outcome(x)]
        scores[w]=(-len(values),float(np.mean([x['D_H_exec_cm'] for x in values])) if values else np.inf,
                   float(np.mean([x['passage_s'] for x in values])) if values else np.inf,w)
    ratio=min(WEIGHT_SCAN,key=lambda w:scores[w])
    final=dict(protocol='Development selection before independent S2/S3/S4',
               observed_resolution_m=.1,
               selection_protocol=frozen_policy,
               B1=dict(budget=budget,budget_plateau_verified=bool(plateau),development_p95_gate=timing_ok,
                       time_s=list(DURATIONS[:budget]),target_speeds=list(TARGET_SPEEDS[:budget]),
                       lateral_fractions=list(OFFSETS[:budget])),
               B3=dict(tracking_ratio=ratio,curve=list(WEIGHT_SCAN)),
               B4=dict(margins=[0.,.2,.4],primary_margin=.2),
               Ours=dict(epsilon_h=0.,sensitivity_epsilon_h=.03),
               S1=dict(gap_m=list(GAPS),factorial_gap_m=list(FACTORIAL_GAPS),lookahead_m=[20.,60.],
                       peek_definition='Rear-axle range, plus front support and stopping allowance in observed box',
                       single_gate='L2 gate 1 only',
                       far_same_side='L2 gap 20, same-side H labels and unchanged geometry'))
    if FROZEN.is_file():
        existing=json.loads(FROZEN.read_text())
        if existing['B1']['budget']!=budget or existing['B3']['tracking_ratio']!=ratio:
            raise RuntimeError('Development refreeze differs from the saved configuration')
        return existing
    FROZEN.write_text(json.dumps(final,indent=2)+'\n')
    print('FROZEN',budget,ratio,'verified plateau',bool(plateau),flush=True)
    return final


def local_profile(path,mode,profile):
    s=np.interp(profile.u,profile.s_to_arc_u,profile.s_to_arc_s)
    components=limit_components(path,s)
    limit=components[:,0:2].min(axis=1) if mode=='curvature' else components.min(axis=1)
    b=np.full(len(s),np.nan)
    b[0]=16.
    for k,step in enumerate(np.diff(profile.u)):
        a=np.clip((limit[k]-b[k])/(2*step),-BRAKE,ACCEL)
        b[k+1]=b[k]+2*a*step
    return b,components,s


def frozen_speed(layouts,out):
    g=layouts['L2']
    obs=rasterize(g,.1,(0.,0.))
    plan=plan_path(obs,State(Pose(0.,0.,0.),4.,0.),'Ours',0.)
    assert plan.path is not None
    path=plan.path
    truth,people=truth_polygons(g)
    lower,upper=path_clearance(path,[truth,*people.values()],stationwise=False)
    assert lower[0,0]>=HARD-2e-6
    ticket=solve_speed(path,4.,False)
    assert ticket.profile
    profile=ticket.profile
    lc,components,s=local_profile(path,'curvature',profile)
    la,_,_=local_profile(path,'all',profile)
    delta=np.diff(profile.u)
    vcap=components.min(1)
    curvature_cap=components[:,:2].min(1)
    columns=dict(sigma_m=profile.u,rear_s_m=s,v_qp_mps=np.sqrt(profile.b),
                 v_local_curvature_mps=np.sqrt(lc),v_local_all_mps=np.sqrt(la),
                 v_full_pointwise_cap_mps=np.sqrt(vcap),
                 v_curvature_pointwise_cap_mps=np.sqrt(curvature_cap))
    rows=[{k:float(v[j]) for k,v in columns.items()} for j in range(len(lc))]
    save_csv(out/'frozen_speed.csv',rows)
    np.savez_compressed(out/'frozen_path_L2_7m.npz',stations=path.stations,states=path.states,jerk=path.jerk)
    def onset(b):
        x=np.flatnonzero(np.diff(b)/(2*delta)<-.05)
        return None if not len(x) else float(profile.u[x[0]])
    result=dict(source='L2 7 m, Ours epsilon_H=0 open-loop, aligned 0.1 m observation',
                minimum_truth_clearance_lower_m=float(lower[0,0]),
                D_H_path_cm=float(100*max(0.,HARD+BH-min(upper[0,1:]))),
                qp_brake_onset_sigma_m=onset(profile.b),local_curvature_brake_onset_sigma_m=onset(lc),
                local_all_brake_onset_sigma_m=onset(la),
                maximum_qp_above_full_cap_mps=float(np.max(np.sqrt(profile.b)-np.sqrt(vcap))),
                maximum_local_curvature_above_curvature_cap_mps=float(np.max(np.sqrt(lc)-np.sqrt(curvature_cap))),
                maximum_local_all_above_full_cap_mps=float(np.max(np.sqrt(la)-np.sqrt(vcap))),
                maximum_local_curvature_above_full_cap_mps=float(np.max(np.sqrt(lc)-np.sqrt(vcap))))
    (out/'frozen_speed_summary.json').write_text(json.dumps(result,indent=2))
    return rows,result


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--stage',choices=('all','development','s1'),default='all')
    p.add_argument('--output',type=Path,default=ROOT/'outputs/s1')
    p.add_argument('--workers',type=int,default=6)
    args=p.parse_args()
    out=args.output.resolve()
    out.mkdir(parents=True,exist_ok=True)
    start=time.monotonic()
    warm_kernels()
    warm_werling()
    layouts=load_layouts()
    workers=min(max(1,args.workers),len(os.sched_getaffinity(0)))
    if args.stage in ('all','development'):
        config=freeze(layouts,workers,out)
    else:
        config=json.loads(FROZEN.read_text())
    if args.stage=='development':
        return
    (out/'frozen.json').write_text(json.dumps(config,indent=2)+'\n')
    points=[('B1',config['B1']['budget']),('B4',.2),('B3',config['B3']['tracking_ratio']),('Ours',0.)]
    tasks=[('gap',gap,gap_layout(layouts['L2'],gap),m,q,60.) for gap in GAPS for m,q in points]
    tasks.extend(('control',None,l,m,q,60.) for l in controls(layouts) for m,q in points)
    tasks.extend(('factorial',gap,gap_layout(layouts['L2'],gap),m,q,h)
                 for gap in FACTORIAL_GAPS for m,q in (('B4',.2),('Ours',0.)) for h in (20.,60.))
    tasks.extend(('sensitivity',gap,gap_layout(layouts['L2'],gap),'Ours',.03,60.) for gap in GAPS)
    rows,plans=run_trials(tasks,workers,out,'s1_trials')
    for name in ('gap','control','factorial','sensitivity'):
        save_csv(out/('s1_'+name+'.csv'),[r for r in rows if r['family']==name])
    speed,stats=frozen_speed(layouts,out)
    from scripts.s1_report import render
    render(out,config,rows,plans,speed,stats,time.monotonic()-start)
    print('S1 COMPLETE',len(rows),round(time.monotonic()-start,2),flush=True)


if __name__=='__main__':
    main()
