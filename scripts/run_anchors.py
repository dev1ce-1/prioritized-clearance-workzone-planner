"""Closed-loop anchors and grid sensitivity."""
import argparse
import csv
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from xml.etree import ElementTree

ROOT=Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0,str(ROOT))

import numpy as np

from src.closed_loop import simulate
from src.geometry import BH, CERT, HARD, Pose, State, truth_polygons
from src.grid_map import RESOLUTIONS, rasterize
from src.path_planners import path_clearance, plan_path
from src.observed_sweep import warm_kernels

NAMES={'L2':'L2 7 m','L2_gap_9':'L2 9 m','L1_gap_6':'L1 6 m','L5':'L5','L_blocked':'L_blocked'}
PILOT_B3={'L2':100.,'L2_gap_9':10.,'L1_gap_6':10.**1.5,'L5':.01}


def load_layouts():
    data=json.loads((ROOT/'configs/frozen_layouts.json').read_text())
    layouts={row['name']:row for row in data}
    walls=[p for p in layouts['L5']['obstacles'] if p['gate'] is None]
    barrier=dict(vertices=[[28.,-4.],[34.,-4.],[34.,4.],[28.,4.]],tag='L',gate=None,side='blocked')
    layouts['L_blocked']=dict(name='L_blocked',road_left_y_m=4.,road_right_y_m=-4.,
                              blocked=True,obstacles=[*walls,barrier])
    return layouts


def scenarios(layouts):
    for name in ('L_blocked','L5','L2','L2_gap_9'):
        if name=='L_blocked':
            configs=[('B4',0.),('Ours',.03)]
        elif name=='L5':
            configs=[('B4',0.),('B3',PILOT_B3[name]),('Ours',0.),('Ours',.03)]
        else:
            configs=[('B4',i) for i in (0.,.2,.4)]
            configs.extend([('B3',PILOT_B3[name]),('Ours',0.),('Ours',.03)])
        for method,param in configs:
            yield layouts[name],method,param


def trial(task):
    layout,method,param=task
    start=time.process_time()
    obs=rasterize(layout,.1,(0.,0.))
    result=simulate(layout,obs,method,param)
    result.summary['cpu_s']=time.process_time()-start
    return result


def sensitivity(task):
    layout,res,shift=task
    obs=rasterize(layout,res,(shift,shift))
    closure=obs.first_closure(0.,60.)
    geoms=truth_polygons(layout)
    x0=State(Pose(0.,0.,0.),4.,0.)
    methods=[('Ours',.03 if layout['name']=='L1_gap_6' else 0.),('B3',PILOT_B3[layout['name']])]
    rows=[]
    for method,param in methods:
        r=dict(layout=layout['name'],res_m=res,shift_m=shift,grid_closed=closure is not None,
               first_grid_closure_m=closure,method=method,parameter=param,observed_verified=False,
               truth_pass=False,D_H_path_cm=None,min_truth_lower_m=None,min_truth_upper_m=None,
               D_H_error_cm=None,tightening_rounds=0,
               reason='grid_hard_width_closed' if closure is not None else '')
        if closure is None:
            plan=plan_path(obs,x0,method,param)
            r.update(tightening_rounds=plan.tightening_rounds,reason=plan.reason)
            if plan.path is not None:
                lo,hi=path_clearance(plan.path,[geoms[0],*geoms[1].values()],stationwise=False)
                pd=float(100.*max(0.,HARD+BH-hi[0,1:].min()))
                pd_upper=float(100.*max(0.,HARD+BH-lo[0,1:].min()))
                r.update(observed_verified=True,truth_pass=bool(lo[0,0]>=HARD-CERT),
                         D_H_path_cm=pd,D_H_error_cm=pd_upper-pd,
                         min_truth_lower_m=float(lo[0,0]),min_truth_upper_m=float(hi[0,0]))
        rows.append(r)
    return rows


def save_csv(path,rows):
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def text_value(v,digits=2):
    return '-' if v is None else f'{v:.{digits}f}'


def table(headers, rows):
    return '\n'.join('| '+' | '.join(map(str,r))+' | ' for r in [headers,['---']*len(headers),*rows])


def summarize_pairs(rows):
    pairs=[]
    for name in ('L1_gap_6','L2','L2_gap_9'):
        for res in RESOLUTIONS:
            a=[r for r in rows if r['layout']==name and r['res_m']==res]
            assert len(a)==4
            def pair(m):
                z=sorted([r for r in a if r['method']==m],key=lambda r:r['shift_m'])
                h=all(r['truth_pass'] for r in z)
                return dict(aligned_D_H_cm=z[0]['D_H_path_cm'] if z[0]['truth_pass'] else None,
                            shifted_D_H_cm=z[1]['D_H_path_cm'] if z[1]['truth_pass'] else None,
                            half_cell_delta_cm=abs(z[0]['D_H_path_cm']-z[1]['D_H_path_cm']) if h else None,
                            aligned_status='pass' if z[0]['truth_pass'] else z[0]['reason'] if not z[0]['observed_verified'] else 'truth_hard_margin',
                            shifted_status='pass' if z[1]['truth_pass'] else z[1]['reason'] if not z[1]['observed_verified'] else 'truth_hard_margin')
            p,q=pair('Ours'),pair('B3')
            pairs.append(dict(layout=name,res_m=res,aligned_closed=a[0]['grid_closed'],
                              shifted_closed=a[2]['grid_closed'],
                              **{'ours_'+k:v for k,v in p.items()},**{'b3_'+k:v for k,v in q.items()}))
    return pairs


def render(out,tests,results,sensitivity_rows,pairs,elapsed,cpu,workers):
    tol=1e-3
    blocks=[x for x in results if x['layout']=='L_blocked']
    wide=[x for x in results if x['layout']=='L5']
    checks=dict(referee=len(tests)==3 and all(x['result']=='PASS' for x in tests),
                blocked=len(blocks)==2 and all(x['status']=='correct_stop' and not x['collision'] for x in blocks),
                wide=len(wide)==4 and all(x['status']=='primary_success' and x['D_H_exec_cm'] is not None
                                          and x['D_H_exec_cm']<=tol for x in wide),
                measured_anchors=len(results)==18,
                sensitivity=len(sensitivity_rows)==36)
    test_table=table(['Test','Outcome'],[[r['name'],r['result']] for r in tests])
    anchor_table=table(['Layout','Method / parameter','Outcome','Executed D_H (cm)','Clearance bound (m)','Passage / end (s)',
                        'Long. / lat. jerk RMS (m/s^3)','Infeasible speed fallbacks','Continuations / emergency brakes','P50/P95 (ms)','Over 200 ms'],[
        [NAMES[x['layout']],f"{x['method']} {x['parameter']:g}",x['status'],text_value(x['D_H_exec_cm']),
         text_value(x['min_truth_lower_m'],4),text_value(x['passage_s'])+'/'+text_value(x['elapsed_s']),
         text_value(x['jerk_lon_rms'])+'/'+text_value(x['jerk_lat_rms']),str(x['speed_unreachable_cycles']),
         f"{x['continue_prev_count']}/{x['emergency_brake_count']}",
         text_value(x['P50_ms'],1)+'/'+text_value(x['P95_ms'],1),
         f"{x['deadline_misses']}/{x['replans']}"] for x in results])
    sens_table=table(['Layout','Resolution (m)','Closed, aligned / shifted','Ours D_H aligned / shifted / change (cm)',
                      'B3 D_H aligned / shifted / change (cm)','Ours aligned / shifted','B3 aligned / shifted'],[
        [NAMES[p['layout']],str(p['res_m']),f"{int(p['aligned_closed'])}/{int(p['shifted_closed'])}",
         ' / '.join(text_value(p['ours_'+x]) for x in ('aligned_D_H_cm','shifted_D_H_cm','half_cell_delta_cm')),
         ' / '.join(text_value(p['b3_'+x]) for x in ('aligned_D_H_cm','shifted_D_H_cm','half_cell_delta_cm')),
         p['ours_aligned_status']+'/'+p['ours_shifted_status'],p['b3_aligned_status']+'/'+p['b3_shifted_status']] for p in pairs])
    closure_table=table(['Resolution','Aligned','Half-cell shift'],[
        [str(r),f"{sum(p['aligned_closed'] for p in pairs if p['res_m']==r)}/3",
         f"{sum(p['shifted_closed'] for p in pairs if p['res_m']==r)}/3"] for r in RESOLUTIONS])
    report=f"""# Anchor trials

{workers} workers, {elapsed:.2f} s elapsed, {cpu:.2f} CPU seconds.

{test_table}

{anchor_table}

## Grid closure

{closure_table}

## Grid sensitivity

{sens_table}
"""
    (out/'report.md').write_text(report,encoding='utf-8')
    (out/'gate.json').write_text(json.dumps(checks,indent=2))
    print(test_table)
    print(anchor_table)
    print(closure_table)
    print(sens_table)
    print('Anchor checks',checks,flush=True)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--output',type=Path,default=ROOT/'outputs/anchors')
    ap.add_argument('--workers',type=int,default=4)
    args=ap.parse_args()
    output=args.output.resolve()
    output.mkdir(parents=True,exist_ok=True)
    start=time.monotonic()
    cmd=[sys.executable,'-m','pytest','-q','-p','no:cacheprovider',
         'tests/test_referee.py',f'--junitxml={output}/test_results.xml']
    exit_code=subprocess.run(cmd,cwd=ROOT,check=False).returncode
    tree=ElementTree.parse(output/'test_results.xml')
    tests=[dict(name=t.get('name'),result='PASS' if not len(t) else 'FAIL') for t in tree.iter('testcase')]
    if exit_code:
        raise RuntimeError('Referee acceptance failed')
    warm_kernels()
    layouts=load_layouts()
    tasks=list(scenarios(layouts))
    results,plans,traces=[],[],[]
    st=[(layouts[name],res,shift) for name in ('L1_gap_6','L2','L2_gap_9')
        for res in RESOLUTIONS for shift in (0.,res/2.)]
    workers=min(max(1,args.workers),len(os.sched_getaffinity(0)))
    sr=[]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for result in pool.map(trial,tasks):
            summary=result.summary
            ident={k:summary[k] for k in ('layout','method','parameter')}
            results.append(summary)
            plans.extend({**ident,**r} for r in result.replan_log)
            traces.extend({**ident,**r} for r in result.trace)
            print(ident,summary['status'],summary['elapsed_s'],summary['phase_counts'],flush=True)
        for pair in pool.map(sensitivity,st):
            sr.extend(pair)
    pairs=summarize_pairs(sr)
    save_csv(output/'unit_tests.csv',tests)
    save_csv(output/'closed_loop.csv',results)
    save_csv(output/'replan_log.csv',plans)
    save_csv(output/'trace50hz.csv',traces)
    save_csv(output/'sensitivity.csv',sr)
    save_csv(output/'half_cell_pairs.csv',pairs)
    cpu=sum(x['cpu_s'] for x in results)
    render(output,tests,results,sr,pairs,time.monotonic()-start,cpu,workers)


if __name__=='__main__':
    main()
