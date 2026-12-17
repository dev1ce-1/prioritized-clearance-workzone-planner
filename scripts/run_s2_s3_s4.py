"""Admitted S2 cohort, paired label controls, and observed noise replay."""
import argparse
import copy
import csv
import gzip
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0,str(ROOT))

import numpy as np
from src.closed_loop import simulate
from src.grid_map import FREE, observed, rasterize
from src.observed_sweep import warm_kernels
from src.werling_planner import BUDGETS, DURATIONS, OFFSETS, TARGET_SPEEDS, warm_werling
from src.witness import make_data
from scripts.run_s1 import check_trace, save_csv

FROZEN=ROOT/'configs/frozen.json'
PROTOCOL=ROOT/'configs/test_protocol.json'
VARIANTS=('original','swapped','both_L','both_H')
NOISE=('sustained','ar1')


def stable_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_frozen():
    payload=FROZEN.read_bytes().replace(b'\r\n',b'\n')
    expected='458a47a572be7dbbabb39af93536cb8302784a16d065bf5a3f2c123bb182207f'
    if hashlib.sha256(payload).hexdigest()!=expected:
        raise RuntimeError('Frozen development configuration changed')
    config=json.loads(payload)
    b=config['B1']
    k=b['budget']
    assert k in BUDGETS
    assert b['time_s']==list(DURATIONS[:k]) and b['target_speeds']==list(TARGET_SPEEDS[:k])
    assert b['lateral_fractions']==list(OFFSETS[:k])
    return config


def method_sets(c):
    b4=c['B4']
    b3=c['B3']['tracking_ratio']
    b1=c['B1']['budget']
    eps=c['Ours']['epsilon_h']
    main=[('B1','B1',b1),('B4 0.2','B4',b4['primary_margin']),
          ('B3 0.01','B3',b3),('Ours 0','Ours',eps)]
    full=[main[0],*[(f'B4 {m:g}','B4',m) for m in b4['margins']],main[2],
          ('B3 10','B3',10.),main[3],('Ours 0.03','Ours',c['Ours']['sensitivity_epsilon_h'])]
    return main,full


def relabel(layout,variant):
    out=copy.deepcopy(layout)
    flip={'H':'L','L':'H'}
    for obstacle in out['obstacles']:
        if obstacle['gate'] is None:
            continue
        if variant=='swapped':
            obstacle['tag']=flip[obstacle['tag']]
        elif variant!='original':
            obstacle['tag']=variant[-1]
    for gate in out['gates']:
        for side in ('left_tag','right_tag'):
            if variant=='swapped':
                gate[side]=flip[gate[side]]
            elif variant!='original':
                gate[side]=variant[-1]
    return out


def schedules(layouts,protocol,out):
    from numpy.random import default_rng
    rng=default_rng(protocol['s4_seed'])
    ticks=protocol['noise']['ticks']
    rho=protocol['noise']['rho']
    signs=rng.permutation(np.array([-1]*10+[1]*10))
    result={}
    rows=[]
    for layout,sign in zip(layouts,signs):
        base=layout['name']
        latent=np.empty(ticks)
        latent[0]=rng.normal()
        for i in range(1,ticks):
            latent[i]=rho*latent[i-1]+np.sqrt(1-rho*rho)*rng.normal()
        seq=np.clip(np.rint(latent),-1,1).astype(int)
        result[base]={'sustained':[int(sign)]*ticks,'ar1':seq.tolist()}
        for mode,codes in result[base].items():
            rows.extend(dict(base_id=base,mode=mode,plan_index=k,t_s=k*.2,shift_cells=v,
                             latent_cells=float(latent[k]) if mode=='ar1' else float(v))
                        for k,v in enumerate(codes))
    save_csv(out/'s4_noise_schedule.csv',rows)
    return result


def shifted_observation(base,shift):
    if shift==0:
        return base
    d=base.res
    good=np.isfinite(base.limits).all(axis=1)
    road_lo=np.min(base.limits[good,0])
    road_hi=np.max(base.limits[good,1])
    y=base.y
    inside=(y>=road_lo-1e-9)&(y+d<=road_hi+1e-9)
    grid=base.grid.copy()
    affected=np.flatnonzero(good&((base.limits[:,0]>road_lo+1e-9)|
                                 (base.limits[:,1]<road_hi-1e-9)))
    for i in affected:
        lo,hi=base.limits[i]+d*shift
        lo=max(lo,road_lo)
        hi=min(hi,road_hi)
        grid[i,inside]=FREE
        grid[i,inside&(y<lo-1e-9)]=base.labels[i,0]
        grid[i,inside&(y+d>hi+1e-9)]=base.labels[i,1]
    return observed(grid,d,base.origin,base.x,base.y)


def run_case(task):
    scene,variant,layout,target,method,p,sequence=task
    obs=rasterize(layout,.1,(0.,0.))
    provider=None
    if sequence is not None:
        maps={k:shifted_observation(obs,k) for k in sorted(set(sequence))}
        provider=lambda i:maps[sequence[i]]
    start=time.process_time()
    result=simulate(layout,obs,method,p,observation_at=provider)
    row=dict(suite=scene,variant=variant,base_id=layout['name'],point=target,**result.summary,
             **check_trace(result.trace),cpu_s=time.process_time()-start)
    ident={k:row[k] for k in ('suite','variant','base_id','point','method','parameter')}
    plans=[]
    for i,e in enumerate(result.replan_log):
        plans.append({**ident,**e,'observed_shift_cells':0 if sequence is None else sequence[i]})
    poses=[{**ident,**e} for e in result.trace]
    return row,plans,poses


def write_next(f,writer,records):
    if writer is None:
        writer=csv.DictWriter(f,fieldnames=list(records[0]))
        writer.writeheader()
    writer.writerows(records)
    return writer


def run_group(name,tasks,out,workers):
    start=time.monotonic()
    summaries,ids=[],set()
    plan_writer,trace_writer=None,None
    with (out/f'{name}_replans.csv').open('w',newline='') as pf, gzip.open(
            out/f'{name}_trace50hz.csv.gz','wt',newline='',compresslevel=3) as tf:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures=[pool.submit(run_case,t) for t in tasks]
            for i,j in enumerate(as_completed(futures),1):
                summary,replans,trace=j.result()
                key=tuple(summary[k] for k in ('suite','variant','base_id','point'))
                if key in ids:
                    raise RuntimeError(f'Duplicate case {key}')
                ids.add(key)
                summaries.append(summary)
                plan_writer=write_next(pf,plan_writer,replans)
                trace_writer=write_next(tf,trace_writer,trace)
                if i%25==0 or i==len(tasks):
                    print(name,i,'/',len(tasks),'elapsed_s',round(time.monotonic()-start,1),flush=True)
    summaries.sort(key=lambda r:(r['suite'],r['base_id'],r['variant'],r['point']))
    save_csv(out/f'{name}_trials.csv',summaries)
    info=dict(cases=len(summaries),wall_s=time.monotonic()-start,
              worker_cpu_s=sum(x['cpu_s'] for x in summaries),workers=workers)
    (out/f'{name}_run.json').write_text(json.dumps(info,indent=2))
    return info


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--stage',choices=('all','generate','S2','S3','S4','analyse'),default='all')
    p.add_argument('--workers',type=int,default=14)
    p.add_argument('--output',type=Path,default=ROOT/'outputs/benchmark')
    args=p.parse_args()
    out=args.output.resolve()
    out.mkdir(parents=True,exist_ok=True)
    c=load_frozen()
    protocol=json.loads(PROTOCOL.read_text())
    key={'frozen_sha256':stable_hash(FROZEN),
         'protocol_sha256':stable_hash(PROTOCOL)}
    binding=out/'run_binding.json'
    if binding.is_file() and json.loads(binding.read_text())!=key:
        raise RuntimeError('Output directory contains a different frozen run')
    binding.write_text(json.dumps(key,indent=2))
    if args.stage!='analyse':
        warm_kernels()
        warm_werling()
    geometry=out/'test_layouts.json'
    if args.stage in ('all','generate') and not geometry.is_file():
        make_data(protocol,out)
    if args.stage=='generate':
        return
    layouts=json.loads(geometry.read_text())
    cases,blocked=layouts['passable'],layouts['blocked']
    assert len(cases)==100 and len(blocked)==10
    selected_s3=cases[slice(*protocol['s3_slice'])]
    selected_s4=cases[slice(*protocol['s4_slice'])]
    workers=min(max(1,args.workers),len(os.sched_getaffinity(0)))
    main_points,full=method_sets(c)
    three=[x for x in main_points if x[1]!='B1']
    if args.stage in ('all','S2'):
        tasks=[(family,'clean',l,*point,None)
               for family,items in [('s2_passable',cases),('s2_blocked',blocked)]
               for l in items for point in full]
        run_group('s2',tasks,out,workers)
    if args.stage in ('all','S3'):
        tasks=[('s3',v,relabel(l,v),*point,None)
               for l in selected_s3 for v in VARIANTS for point in three]
        run_group('s3',tasks,out,workers)
    if args.stage in ('all','S4'):
        schedule=schedules(selected_s4,protocol,out)
        tasks=[('s4',v,l,*point,schedule[l['name']][v])
               for l in selected_s4 for v in NOISE for point in main_points]
        run_group('s4',tasks,out,workers)
    if args.stage in ('all','analyse'):
        from scripts.benchmark_analysis import analyse
        analyse(out,c,protocol,layouts)
    if stable_hash(FROZEN)!=key['frozen_sha256']:
        raise RuntimeError('Frozen values changed while the benchmark ran')


if __name__=='__main__':
    main()
