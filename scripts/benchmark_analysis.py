"""Paired statistics for S2-S4."""
import csv
import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from scripts.run_anchors import save_csv

STATUS=('primary_success','collision','hard_margin_violation','correct_stop','false_rejection','timeout')
POINTS=('B1','B4 0','B4 0.2','B4 0.4','B3 0.01','B3 10','Ours 0','Ours 0.03')
MAIN=('B1','B4 0.2','B3 0.01','Ours 0')
VARIANTS=('original','swapped','both_L','both_H')


def read(path):
    opener=gzip.open if str(path).endswith('.gz') else open
    with opener(path,'rt',newline='') as f:
        return list(csv.DictReader(f))


def ok(x):
    return x['status']=='primary_success'


def avg(x):
    return float(np.mean(x)) if len(x) else None


def med(x):
    return float(np.median(x)) if len(x) else None


def metric(rows,key):
    return [float(r[key]) for r in rows if r.get(key) not in ('',None)]


def status_rows(rows,plans,points):
    latency=defaultdict(list)
    for r in plans:
        latency[r['point']].append(float(r['latency_ms']))
    result=[]
    for m in points:
        r=[x for x in rows if x['point']==m]
        counts=Counter(x['status'] for x in r)
        good=[x for x in r if ok(x)]
        lt=np.array(latency[m])
        assert len(lt)==sum(int(x['replans']) for x in r)
        result.append(dict(point=m,n=len(r),**{k:counts[k] for k in STATUS},
                           mean_D_H_success_cm=avg(metric(good,'D_H_exec_cm')),
                           median_D_H_success_cm=med(metric(good,'D_H_exec_cm')),
                           median_passage_success_s=med(metric(good,'passage_s')),
                           median_jerk_lon_rms=med(metric(r,'jerk_lon_rms')),
                           median_jerk_lat_rms=med(metric(r,'jerk_lat_rms')),
                           continue_prev=sum(map(int,metric(r,'continue_prev_count'))),
                           emergency_brake=sum(map(int,metric(r,'emergency_brake_count'))),
                           uncertified_emergency=sum(map(int,metric(r,'unverified_brake_cycles'))),
                           speed_unreachable=sum(map(int,metric(r,'speed_unreachable_cycles'))),
                           replans=len(lt),P50_ms=float(np.percentile(lt,50)),P95_ms=float(np.percentile(lt,95)),
                           deadline_misses=int(np.sum(lt>200.)),deadline_pct=float(np.mean(lt>200.)*100)))
    return result


def index(rows, *fields):
    result={}
    for row in rows:
        key=tuple(row[k] for k in fields)
        if key in result:
            raise RuntimeError(f'Duplicate analysis key {key}')
        result[key]=row
    return result


def confidence(x,draws):
    if not len(x):
        return dict(mean=None,mean_lo=None,mean_hi=None,median=None,median_lo=None,median_hi=None)
    v=np.asarray(x)
    samples=v[draws]
    q=np.percentile(samples.mean(1),[2.5,97.5])
    z=np.percentile(np.median(samples,axis=1),[2.5,97.5])
    return dict(mean=float(v.mean()),mean_lo=float(q[0]),mean_hi=float(q[1]),median=float(np.median(v)),
                median_lo=float(z[0]),median_hi=float(z[1]))


def paired(rows,base_ids,seed,reps,cohort):
    by=index(rows,'base_id','point')
    summary,raw,counts=[],[],[]
    for i,opponent in enumerate(('B3 0.01','B4 0.2','B1')):
        ones=[]
        status=Counter()
        for base in base_ids:
            a,b=by[base,'Ours 0'],by[base,opponent]
            status[ok(a),ok(b)]+=1
            if not (ok(a) and ok(b)):
                continue
            ones.append(dict(base_id=base,opponent=opponent,
                             delta_D_H_cm=float(a['D_H_exec_cm'])-float(b['D_H_exec_cm']),
                             delta_travel_s=float(a['passage_s'])-float(b['passage_s']),
                             ours_deficit_cm=float(a['D_H_exec_cm']),opponent_deficit_cm=float(b['D_H_exec_cm'])))
        n=len(ones)
        rng=np.random.default_rng(seed+i)
        draws=rng.integers(0,n,size=(reps,n)) if n else None
        for k in ('delta_D_H_cm','delta_travel_s'):
            stats=confidence([r[k] for r in ones],draws)
            summary.append(dict(cohort=cohort,opponent=opponent,metric=k,eligible=n,resamples=reps,**stats))
        counts.append(dict(cohort=cohort,opponent=opponent,n=len(base_ids),both_success=status[True,True],
                           ours_only=status[True,False],opponent_only=status[False,True],
                           both_fail=status[False,False]))
        raw.extend(ones)
    return summary,counts,raw


def main_pareto(rows):
    by=index(rows,'base_id','point')
    ids=sorted({r['base_id'] for r in rows})
    common=[i for i in ids if all(ok(by[i,m]) for m in POINTS)]
    points=[]
    for m in POINTS:
        n=sum(ok(by[i,m]) for i in ids)
        measured=[float(by[i,m]['D_H_exec_cm']) for i in common]
        points.append(dict(point=m,eligible_layouts=len(ids),success=n,success_pct=100*n/len(ids),
                           common_success_n=len(common),mean_common_D_H_cm=avg(measured),
                           median_common_D_H_cm=med(measured)))
    return points,common


def trajectory_data(path):
    result=defaultdict(list)
    with gzip.open(path,'rt',newline='') as stream:
        for r in csv.DictReader(stream):
            result[r['base_id'],r['point'],r['variant']].append([float(r['x_m']),float(r['y_m'])])
    return {k:np.asarray([[0.,0.],*v]) for k,v in result.items()}


def interpolate(track,s):
    position,identity=np.unique(track[:,0],return_index=True)
    return np.interp(s,position,track[identity,1],left=np.nan,right=np.nan)


def semantic_analysis(rows,trajectory,layouts,deadband,methods=('Ours 0','B3 0.01')):
    by=index(rows,'base_id','point','variant')
    contrasts=[]
    invariance=[]
    for z in layouts:
        base=z['name']
        neutral=trajectory[base,'B4 0.2','original']
        largest=0.
        identical=True
        for v in VARIANTS:
            q=trajectory[base,'B4 0.2',v]
            if q.shape!=neutral.shape:
                identical=False
            else:
                largest=max(largest,float(np.max(np.abs(q-neutral))))
        invariance.append(dict(base_id=base,same_trace_shape=identical,
                               max_absolute_state_XY_difference_m=largest if identical else None))
        if not identical or largest>1e-7:
            raise RuntimeError(f'B4 sees semantic-only differences in {base}')
        for method in methods:
            trio=[by[base,method,'original'],by[base,method,'swapped'],by[base,'B4 0.2','original']]
            eligible=all(ok(r) for r in trio)
            for i,g in enumerate(z['gates'],1):
                a=b=neg=cosine=separate=None
                decisive=flip=None
                if eligible:
                    s=np.linspace(g['s_start_m'],g['s_end_m'],31)
                    y0=interpolate(neutral,s)
                    al=interpolate(trajectory[base,method,'original'],s)-y0
                    be=interpolate(trajectory[base,method,'swapped'],s)-y0
                    assert np.isfinite(al).all() and np.isfinite(be).all()
                    a,b=float(np.mean(al)),float(np.mean(be))
                    decisive=abs(a)>deadband and abs(b)>deadband
                    flip=(a*b<0.) if decisive else None
                    norm=np.linalg.norm(al)*np.linalg.norm(be)
                    if norm>1e-12:
                        cosine=float(-np.dot(al,be)/norm)
                    neg=float(np.sqrt(np.mean((al+be)**2)))
                    away=-1. if g['left_tag']=='H' else 1.
                    separate=away*(a-b)
                contrasts.append(dict(base_id=base,point=method,gate=i,triple_success=eligible,
                                      original_status=trio[0]['status'],swapped_status=trio[1]['status'],
                                      B4_status=trio[2]['status'],original_offset_m=a,swapped_offset_m=b,
                                      decisive=decisive,flipped=flip,opposite_cosine=cosine,
                                      mirror_residual_rms_m=neg,away_of_original_H_difference_m=separate))
    return contrasts,invariance


def noise_results(rows,clean,s4_ids):
    clean=[x for x in clean if x['base_id'] in s4_ids and x['point'] in MAIN]
    result=[]
    for mode,subset in [('clean',clean),*((k,[x for x in rows if x['variant']==k]) for k in ('sustained','ar1'))]:
        for m in MAIN:
            points=[r for r in subset if r['point']==m]
            assert len(points)==20
            outcomes=Counter(r['status'] for r in points)
            good=[r for r in points if ok(r)]
            result.append(dict(mode=mode,point=m,n=len(points),**{k:outcomes[k] for k in STATUS},
                               collision_rate_pct=100*sum(r['collision']=='True' for r in points)/len(points),
                               **{'hard_intrusion_rate_pct':100*sum(r['hard_intrusion']=='True' for r in points)/len(points)},
                               hard_violation_only_pct=100*outcomes['hard_margin_violation']/len(points),
                               primary_success_pct=100*outcomes['primary_success']/len(points),
                               mean_D_H_success_cm=avg(metric(good,'D_H_exec_cm')),
                               median_passage_success_s=med(metric(good,'passage_s'))))
    return result


def first_contact_audit(path, trials):
    expected={(r['base_id'],r['point'],r['variant']) for r in trials if r['collision']=='True'}
    first={}
    with gzip.open(path,'rt',newline='') as f:
        for r in csv.DictReader(f):
            key=(r['base_id'],r['point'],r['variant'])
            if key in expected and key not in first and float(r['min_dist_step_upper_m'])==0.:
                first[key]={k:r[k] for k in ('base_id','point','variant','t_s','x_m','y_m','speed_mps',
                            'phase','min_dist_step_lower_m','min_dist_step_upper_m')}
    if set(first)!=expected:
        raise RuntimeError(f'Collision trials without an exact-contact upper bound: {sorted(expected-set(first))}')
    return [first[k] for k in sorted(first)]


def s3_variant_table(rows,methods=('Ours 0','B3 0.01','B4 0.2')):
    result=[]
    for m in methods:
        for v in VARIANTS:
            rr=[r for r in rows if r['point']==m and r['variant']==v]
            assert len(rr)==20
            a=[r for r in rr if ok(r)]
            result.append(dict(point=m,variant=v,n=len(rr),success=len(a),
                               collision=sum(r['collision']=='True' for r in rr),
                               hard_intrusion=sum(r['hard_intrusion']=='True' for r in rr),
                               mean_D_H_success_cm=avg(metric(a,'D_H_exec_cm')),
                               DH_success_n=len(metric(a,'D_H_exec_cm')),
                               median_passage_s=med(metric(a,'passage_s'))))
    return result


def analyse(out,cfg,protocol,layout_file):
    stages={k:read(out/f'{k}_trials.csv') for k in ('s2','s3','s4')}
    ps={k:read(out/f'{k}_replans.csv') for k in stages}
    assert [len(stages[k]) for k in ('s2','s3','s4')]==[880,240,160]
    clean=[r for r in stages['s2'] if r['suite']=='s2_passable']
    blocked=[r for r in stages['s2'] if r['suite']=='s2_blocked']
    total=status_rows(clean,[r for r in ps['s2'] if r['suite']=='s2_passable'],POINTS)
    stop=status_rows(blocked,[r for r in ps['s2'] if r['suite']=='s2_blocked'],POINTS)
    ids=sorted({r['base_id'] for r in clean})
    draws=read(out/'s2_sampling_ledger.csv')
    accepted=[r for r in draws if r['accepted']=='True']
    assert sorted(r['base_id'] for r in accepted)==ids
    asym=[r['base_id'] for r in accepted if r['asymmetric_opposite_H']=='True']
    stats,contingency,diff=paired(clean,ids,protocol['bootstrap_seed'],protocol['bootstrap_resamples'],'all')
    stats_sub,cont_sub,raw_sub=paired(clean,asym,protocol['bootstrap_seed']+100,protocol['bootstrap_resamples'],
                                    'asymmetric_opposite_H')
    pareto,common=main_pareto(clean)
    records=layout_file['passable']
    layouts=records[slice(*protocol['s3_slice'])]
    traj=trajectory_data(out/'s3_trace50hz.csv.gz')
    contrasts,invariance=semantic_analysis(stages['s3'],traj,layouts,protocol['s3_deadband_m'])
    s3=s3_variant_table(stages['s3'])
    s4=noise_results(stages['s4'],clean,[l['name'] for l in records[slice(*protocol['s4_slice'])]])
    contacts=first_contact_audit(out/'s4_trace50hz.csv.gz',stages['s4'])
    schedules=index(read(out/'s4_noise_schedule.csv'),'base_id','mode','plan_index')
    for row in ps['s4']:
        k=round(float(row['t_s'])/.2)
        assert row['observed_shift_cells']==schedules[row['base_id'],row['variant'],str(k)]['shift_cells']
    figures=out/'figures'
    figures.mkdir(exist_ok=True)
    for name,rows in [('s2_main_table.csv',total),('s2_blocked_anchors_table.csv',stop),
                      ('s2_pair_contingency.csv',contingency+cont_sub),
                      ('s2_paired_bootstrap.csv',stats+stats_sub),('s2_pair_differences.csv',diff),
                      ('s3_variants_table.csv',s3),('s3_flip_by_gate.csv',contrasts),('s3_B4_invariance.csv',invariance),
                      ('s4_noise_table.csv',s4),('s4_first_contact_audit.csv',contacts)]:
        save_csv(out/name,rows)
    metadata=dict(generated_draws=len(draws),admitted=len(accepted),asymmetric_opposite_H_n=len(asym),
                  opposite_H_n=sum(r['opposite_H']=='True' for r in accepted),all_methods_common_n=len(common),
                  common_base_ids=common,gate_flip_deadband_m=protocol['s3_deadband_m'],
                  bootstrap_resamples=protocol['bootstrap_resamples'])
    (out/'summary_metadata.json').write_text(json.dumps(metadata,indent=2))
    from scripts.benchmark_figures import figures_all
    figures_all(figures,pareto,diff,stats,contrasts,layouts,traj,s4)
    from scripts.benchmark_tables import render
    render(out,cfg,metadata,total,stop,stats+stats_sub,contingency+cont_sub,s3,contrasts,invariance,s4,ps,contacts)
