"""Pair the supplement with the archived benchmark and rescore ordinary-side clearance."""
import csv
import gzip
import json
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import groupby

import numpy as np
from shapely.geometry import Polygon
from shapely.ops import unary_union

from scripts.run_supplement import EFFECTIVE, STAGE_SUM, stable_hash
from scripts.run_anchors import save_csv
from scripts.benchmark_analysis import (
    POINTS, avg, confidence, index, med, metric, ok, read, s3_variant_table, semantic_analysis,
    status_rows, trajectory_data,
)
from src.closed_loop import SIM_DT
from src.geometry import Arc, BL, HARD, Pose, RADIUS, WHEELBASE, sweep_curve, worker_windows

SUP_POINTS=(STAGE_SUM,EFFECTIVE)
ALL_POINTS=(*POINTS,*SUP_POINTS)
TRACE_FIELDS=('t_s','x_m','y_m','yaw_rad','steer_rad')


def identity(r):
    return r['base_id'],r['point']


def verify(binding,out,final):
    if (stable_hash(final/'test_layouts.json')!=binding['layouts_sha256'] or
            stable_hash(out/'b3_eff_frozen.json')!=binding['development_freeze_sha256']):
        raise RuntimeError('Test cohort or development lock changed')


def split(rows,suite):
    return [r for r in rows if r['suite']==suite]


def pair_results(rows,cohorts,seed,draws):
    by=index(rows,'base_id','point')
    summary,raw,counts=[],[],[]
    for k,(cohort,identities) in enumerate(cohorts.items()):
        for j,m in enumerate(SUP_POINTS):
            pairs=[]
            contingency=np.zeros((2,2),dtype=int)
            for base in identities:
                a,b=by[base,'Ours 0'],by[base,m]
                success_a,success_b=ok(a),ok(b)
                contingency[int(success_a),int(success_b)]+=1
                if success_a and success_b:
                    pairs.append(dict(cohort=cohort,base_id=base,opponent=m,
                                      delta_D_H_cm=float(a['D_H_exec_cm'])-float(b['D_H_exec_cm']),
                                      delta_travel_s=float(a['passage_s'])-float(b['passage_s']),
                                      ours_D_H_cm=float(a['D_H_exec_cm']),
                                      opponent_D_H_cm=float(b['D_H_exec_cm'])))
            n=len(pairs)
            rng=np.random.default_rng(seed+100*k+j)
            resample=rng.integers(0,n,size=(draws,n)) if n else None
            for field in ('delta_D_H_cm','delta_travel_s'):
                summary.append(dict(cohort=cohort,opponent=m,metric=field,eligible=n,resamples=draws,
                                    **confidence([r[field] for r in pairs],resample)))
            counts.append(dict(cohort=cohort,opponent=m,n=len(identities),both_success=int(contingency[1,1]),
                               ours_only=int(contingency[1,0]),opponent_only=int(contingency[0,1]),
                               both_fail=int(contingency[0,0])))
            raw.extend(pairs)
    return summary,counts,raw


def s2_b3_diagnosis(rows):
    by=index(rows,'base_id','point')
    gates=[]
    for base in sorted({r['base_id'] for r in rows}):
        quiet,tracking=(by[base,p] for p in ('B3 0.01','B3 10'))
        if ok(quiet) and ok(tracking):
            row=dict(base_id=base)
            for name in ('D_H1_exec_cm','D_H2_exec_cm','D_H_exec_cm','jerk_lat_rms',
                         'speed_unreachable_cycles','emergency_brake_count'):
                a,b=quiet[name],tracking[name]
                row['delta_'+name]=float(b)-float(a) if a and b else None
            gates.append(row)
    return gates


def run_metrics(rows,plans):
    new=[r for r in rows if r['point'] in SUP_POINTS]
    main=status_rows(new,[r for r in plans if r['point'] in SUP_POINTS],SUP_POINTS)
    for row in main:
        runs=[r for r in new if r['point']==row['point']]
        good=[r for r in runs if ok(r)]
        row.update(mean_passage_success_s=avg(metric(good,'passage_s')),
                   mean_jerk_lon_rms=avg(metric(runs,'jerk_lon_rms')),
                   mean_jerk_lat_rms=avg(metric(runs,'jerk_lat_rms')))
    return main


def brake_cycles(trials,plans):
    groups=defaultdict(list)
    for r in plans:
        groups[identity(r)].append(r)
    runs=[]
    assert len(groups)==len(trials)
    for r in trials:
        rr=groups[identity(r)]
        continued=certified=uncertified=cert_hold=uncert_hold=0
        for p in rr:
            moving_brake=p['emergency_brake']=='True'
            verified=(p['verified_brake']=='True')
            unverified=(p['unverified_brake']=='True')
            if moving_brake:
                assert verified!=unverified
                certified+=int(verified)
                uncertified+=int(unverified)
            else:
                cert_hold+=int(verified)
                uncert_hold+=int(unverified)
            assert (p['reason']=='continue_prev')==(p['continued_previous']=='True')
            continued+=int(p['continued_previous']=='True')
        assert continued==int(r['continue_prev_count'])
        assert certified+uncertified==int(r['emergency_brake_count'])
        assert certified+cert_hold==int(r['verified_brake_cycles'])
        assert uncertified+uncert_hold==int(r['unverified_brake_cycles'])
        assert len(rr)==int(r['replans'])
        runs.append(dict(base_id=r['base_id'],point=r['point'],status=r['status'],continue_prev=continued,
                         certified_emergency=certified,uncertified_emergency=uncertified,
                         emergency_total=certified+uncertified,certified_stationary_hold_cycles=cert_hold,
                         uncertified_stationary_hold_cycles=uncert_hold))
    result=[]
    for m in ALL_POINTS:
        rr=[r for r in runs if r['point']==m]
        assert len(rr)==100
        v=[r['emergency_total'] for r in rr]
        result.append(dict(point=m,n_trials=len(rr),**{k:sum(r[k] for r in rr) for k in
                           ('continue_prev','certified_emergency','uncertified_emergency','emergency_total',
                            'certified_stationary_hold_cycles','uncertified_stationary_hold_cycles')},
                           emergency_count_median=med(v),emergency_count_P95=float(np.percentile(v,95))))
    return runs,result


def first_brake_rejections(trials,plans):
    failures={r['base_id'] for r in trials if r['point']==STAGE_SUM and r['status']=='false_rejection'}
    first={}
    for p in plans:
        base=p['base_id']
        if (base in failures and base not in first and p['point']==STAGE_SUM and
                p['emergency_brake']=='True'):
            first[base]={k:p[k] for k in ('base_id','t_s','x_m','path_reason','new_candidate_reason',
                                         'continuation_reason','tightening_rounds')}
    if set(first)!=failures:
        raise RuntimeError('Incomplete Stage1-Sum false-rejection audit')
    return [first[k] for k in sorted(first)]


def trace_tasks(paths,layouts,trials):
    trials_by=index(trials,'base_id','point')
    known=set()
    for path in paths:
        with gzip.open(path,'rt',newline='') as f:
            for key,data in groupby(csv.DictReader(f),identity):
                rr=list(data)
                if rr[0]['suite']!='s2_passable':
                    continue
                if key in known:
                    raise RuntimeError(f'Trace is repeated or not contiguous: {key}')
                known.add(key)
                pp=np.array([[float(r[k]) for k in TRACE_FIELDS] for r in rr])
                record=trials_by[key]
                ends=np.array([float(record[k]) for k in ('elapsed_s','end_x_m','end_y_m')])
                np.testing.assert_allclose(pp[-1,:3],ends,atol=1e-9,rtol=0.)
                yield record,layouts[key[0]],pp
    assert known==set(trials_by)


def rescore(task):
    trial,layout,trace=task
    groups=defaultdict(list)
    for feature in layout['obstacles']:
        if feature['gate'] in (1,2) and feature['tag']=='L':
            groups[feature['gate'],feature['side']].append(Polygon(feature['vertices']))
    positions=np.vstack((np.zeros(4),trace[:,:4]))
    np.testing.assert_allclose(np.diff(positions[:,0]),SIM_DT,atol=1e-10,rtol=0.)
    yaw=np.diff(positions[:,3])
    travel=np.linalg.norm(np.diff(positions[:,1:3],axis=0),axis=1)/np.sinc(yaw/(2*np.pi))
    curvature=np.tan(trace[:,4])/WHEELBASE
    np.testing.assert_allclose(curvature*travel,yaw,atol=1e-10,rtol=0.)
    mid=positions[:-1,3]+yaw/2.
    chord=travel*np.sinc(curvature*travel/(2*np.pi))
    expected=np.column_stack((np.cos(mid)*chord,np.sin(mid)*chord))
    np.testing.assert_allclose(expected,np.diff(positions[:,1:3],axis=0),atol=1e-9,rtol=0.)

    sides=[]
    for (gate,side),elements in sorted(groups.items()):
        polygon=unary_union(elements)
        x0,_,x1,_=polygon.bounds
        starts=positions[:-1,1]
        nearby=np.flatnonzero((starts+travel+RADIUS>=x0)&(starts-travel-RADIUS<=x1))
        lower=upper=np.inf
        count=0
        for i in nearby:
            arc=Arc(Pose(*map(float,positions[i,1:4])),float(curvature[i]),float(travel[i]))
            windows=worker_windows(arc,polygon)
            if not windows:
                continue
            count+=1
            for a,b in windows:
                gap=sweep_curve(lambda u:arc.at(a+u),b-a,arc.second_bound,polygon)
                lower=min(lower,gap.lower)
                upper=min(upper,gap.upper)
        sides.append(dict(base_id=trial['base_id'],point=trial['point'],status=trial['status'],
                          gate=gate,side=side,steps=count,min_L_clearance_m=upper if count else None,
                          min_L_clearance_lower_m=lower if count else None))
    observed=[s for s in sides if s['steps']]
    if ok(trial) and len(observed)!=len(sides):
        raise RuntimeError(f'Success did not cover every ordinary-side gate in {identity(trial)}')
    low=min((s['min_L_clearance_lower_m'] for s in observed),default=None)
    high=min((s['min_L_clearance_m'] for s in observed),default=None)
    return dict(base_id=trial['base_id'],point=trial['point'],status=trial['status'],
                ordinary_side_n=len(sides),observed_sides=len(observed),min_L_clearance_m=high,
                min_L_clearance_lower_m=low,D_L_exec_cm=None if high is None else 100*max(0.,HARD+BL-high),
                D_L_exec_upper_cm=None if low is None else 100*max(0.,HARD+BL-low)),sides


def ordinary_results(out,final,layouts,trials,workers):
    start=time.monotonic()
    files=[where/'s2_trace50hz.csv.gz' for where in (final,out)]
    runs,sides=[],[]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i,(r,s) in enumerate(pool.map(rescore,trace_tasks(files,layouts,trials),chunksize=4),1):
            runs.append(r)
            sides.extend(s)
            if i%250==0:
                print('ordinary sides',i,'/',len(trials),'elapsed_s',round(time.monotonic()-start,1),flush=True)
    results=[]
    for m in ALL_POINTS:
        rr=[r for r in runs if r['point']==m]
        assert len(rr)==100
        for cohort,x in [('all_observed',rr),('primary_success',[r for r in rr if ok(r)])]:
            dc=metric(x,'D_L_exec_cm')
            clear=metric(x,'min_L_clearance_m')
            error=[r['min_L_clearance_m']-r['min_L_clearance_lower_m']
                   for r in x if r['min_L_clearance_m'] is not None]
            results.append(dict(point=m,cohort=cohort,trials=len(x),entered_ordinary_windows=len(dc),
                                all_ordinary_windows=sum(r['ordinary_side_n']>0 and
                                                        r['observed_sides']==r['ordinary_side_n'] for r in x),
                                mean_D_L_cm=avg(dc),median_D_L_cm=med(dc),
                                P95_D_L_cm=float(np.percentile(dc,95)) if dc else None,
                                mean_min_L_clearance_cm=100*avg(clear) if clear else None,
                                P10_min_L_clearance_cm=100*float(np.percentile(clear,10)) if clear else None,
                                max_certificate_gap_cm=100*max(error) if error else None))
    save_csv(out/'ordinary_side_trials.csv',sorted(runs,key=identity))
    save_csv(out/'ordinary_side_by_gate.csv',sorted(sides,key=lambda r:(*identity(r),r['gate'],r['side'])))
    return results


def analyse(out,final,config,protocol,workers):
    binding=json.loads((out/'test_binding.json').read_text())
    verify(binding,out,final)
    old,new=[read(where/'s2_trials.csv') for where in (final,out)]
    pp=[read(where/'s2_replans.csv') for where in (final,out)]
    passable=split(old+new,'s2_passable')
    passed_plans=split(pp[0]+pp[1],'s2_passable')
    blocked=split(new,'s2_blocked')
    old_orig=read(final/'s3_trials.csv')
    new_s3=read(out/'s3_trials.csv')
    assert len(old)==880 and len(new)==220 and len(passable)==1000 and len(new_s3)==80
    trials_layouts=json.loads((final/'test_layouts.json').read_text())['passable']
    lookup={l['name']:l for l in trials_layouts}
    asym=sorted(x['base_id'] for x in read(final/'s2_sampling_ledger.csv')
                if x['accepted']=='True' and x['asymmetric_opposite_H']=='True')
    assert len(asym)==36 and set(asym)<=set(lookup)
    cohorts={'all':sorted(lookup),'asymmetric_opposite_H':asym}
    boot,contingency,diffs=pair_results(passable,cohorts,protocol['bootstrap_seed'],protocol['bootstrap_resamples'])
    main=run_metrics(passable,passed_plans)
    stop=run_metrics(blocked,split(pp[1],'s2_blocked'))
    b3_post=s2_b3_diagnosis(split(old,'s2_passable'))
    complete=old_orig+new_s3
    tracks={**trajectory_data(final/'s3_trace50hz.csv.gz'),**trajectory_data(out/'s3_trace50hz.csv.gz')}
    flip,_=semantic_analysis(complete,tracks,trials_layouts[slice(*protocol['s3_slice'])],protocol['s3_deadband_m'],
                             ('Ours 0','B3 0.01',EFFECTIVE))
    s3=s3_variant_table(complete,('Ours 0','B3 0.01','B4 0.2',EFFECTIVE))
    per_case,braking=brake_cycles(passable,passed_plans)
    rejections=first_brake_rejections(passable,passed_plans)
    for file,rows in [('s2_new_main_table',main),('s2_new_blocked_table',stop),('s2_paired_bootstrap',boot),
                      ('s2_pair_contingency',contingency),('s2_pair_differences',diffs),('b3_s2_gate_diagnosis',b3_post),
                      ('s3_flips_by_gate',flip),('s3_variants_table',s3),('braking_trials',per_case),
                      ('braking_summary',braking),('stage1_sum_first_brake',rejections)]:
        save_csv(out/(file+'.csv'),rows)
    ordinary=ordinary_results(out,final,lookup,passable,workers)
    save_csv(out/'ordinary_side_summary.csv',ordinary)
    from scripts.supplement_tables import render
    render(out,config,main,stop,boot,contingency,flip,s3,b3_post,braking,ordinary,rejections)
    verify(binding,out,final)
