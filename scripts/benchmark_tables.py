"""S2-S4 outcome tables and paired intervals."""
import json
from collections import Counter

import numpy as np

from scripts.benchmark_analysis import STATUS, MAIN, read, avg, med

CT=('Completions','Collisions','Hard-margin intrusions','Correct stops','False rejections','Timeouts')
BASELINES=('B3 0.01','B4 0.2','B1')


def v(x,d=2):
    return '-' if x is None else f'{float(x):.{d}f}'


def table(headers,rows):
    return '\n'.join('| '+' | '.join(str(x) for x in row)+' |' for row in [headers,['---']*len(headers),*rows])


def interval(x,key):
    if x[key] is None:
        return '-'
    return f"{v(x[key])} [{v(x[key+'_lo'])}, {v(x[key+'_hi'])}]"


def render(out,config,meta,main,blocked,stats,contingency,s3,contrasts,invariance,s4,plans,contacts):
    main_table=table(['Operating point',*CT,'Mean D_H (cm)','Median passage (s)','Median long. / lat. jerk RMS (m/s^3)',
                      'Continuations / emergency brakes','P50/P95 (ms)','Over 200 ms'],[
        [r['point'],*[r[k] for k in STATUS],v(r['mean_D_H_success_cm']),v(r['median_passage_success_s']),
         v(r['median_jerk_lon_rms'])+' / '+v(r['median_jerk_lat_rms']),
         f"{r['continue_prev']} / {r['emergency_brake']}",v(r['P50_ms'],1)+' / '+v(r['P95_ms'],1),
         f"{r['deadline_misses']}/{r['replans']} ({v(r['deadline_pct'])}%)"] for r in main])
    a_stop=table(['Operating point',*CT,'Correct stop rate'],[
        [r['point'],*[r[k] for k in STATUS],f"{100*r['correct_stop']/r['n']:.0f}%"] for r in blocked])
    paired=table(['Cohort','Comparator','Both completed','Ours only','Comparator only','Neither completed'],[
        [r['cohort'],r['opponent'],r['both_success'],r['ours_only'],r['opponent_only'],r['both_fail']]
         for r in contingency])
    b_table=[]
    for cohort in ('all','asymmetric_opposite_H'):
        for m in BASELINES:
            pair=[r for r in stats if r['cohort']==cohort and r['opponent']==m]
            assert len(pair)==2
            d,t=pair
            b_table.append([cohort,m,d['eligible'],interval(d,'mean'),interval(d,'median'),
                            interval(t,'mean'),interval(t,'median')])
    boot=table(['Cohort','Comparator','n','Mean deficit difference and CI (cm)','Median deficit difference and CI (cm)',
                'Mean time difference and CI (s)','Median time difference and CI (s)'],b_table)
    marg=config['selection_protocol']['margin_definitions']
    status={r['point']:r for r in main}
    comparisons=[]
    for m in BASELINES:
        a,b=[r for r in stats if r['cohort']=='all' and r['opponent']==m]
        difference=status['Ours 0']['primary_success']-status[m]['primary_success']
        outcome=(abs(b['mean_lo'])<=marg['paired_passage_time_equivalence_seconds'] and
                 abs(b['mean_hi'])<=marg['paired_passage_time_equivalence_seconds']) if b['eligible'] else False
        gain=(a['mean_hi']<-marg['meaningful_personnel_deficit_reduction_strictly_above_cm']
              if a['eligible'] else False)
        comparisons.append([m,f'{difference:+.0f} pp',
                            'Yes' if difference>=-marg['primary_success_noninferiority_percentage_points'] else 'No',
                            'Yes' if gain else 'No','Yes' if outcome else 'No'])
    decisions=table(['Comparator','Completion difference','Within 5 pp margin','Mean deficit CI below -2 cm',
                     'Mean time CI within +/-0.5 s'],comparisons)
    flip=[]
    for m in ('Ours 0','B3 0.01'):
        g=[r for r in contrasts if r['point']==m]
        a=[r for r in g if r['triple_success']]
        d=[r for r in a if r['decisive']]
        nf=sum(bool(r['flipped']) for r in d)
        flip.append([m,str(len({r['base_id'] for r in a}))+'/20',f'{nf}/{len(d)}',
                     v(med([r['mirror_residual_rms_m']*100 for r in a]),2),
                     v(avg([r['away_of_original_H_difference_m']*100 for r in a]),2),
                     v(med([r['opposite_cosine'] for r in a if r['opposite_cosine'] is not None]),3)])
    ft=table(['Method','Joint completions across original, swapped and neutral','Reversals / decisive gates','Median mirror RMS (cm)',
              'Mean shift away from original H (cm)','Median opposite cosine'],flip)
    st=table(['Method','Labels','Completions / 20','Collisions','Intrusions including contacts','Completions with H','Mean deficit on completions (cm)'],[
        [r['point'],r['variant'],f"{r['success']}/20",r['collision'],r['hard_intrusion'],r['DH_success_n'],
         v(r['mean_D_H_success_cm'])] for r in s3])
    nt=table(['Mode','Method','Completions','Contact rate (%)','Hard-margin intrusion rate (%)','Mean deficit on completions (cm)',
              'Median passage on completions (s)'],[
        [r['mode'],r['point'],f"{r['primary_success']}/{r['n']}",v(r['collision_rate_pct'],1),
         v(r['hard_intrusion_rate_pct'],1),v(r['mean_D_H_success_cm']),v(r['median_passage_success_s'])]
        for r in s4])
    nw=table(['Mode','Method','Trials','Replan P50/P95 (ms)','Over 200 ms'],[
        [mode,m,20,f'{np.percentile(lat,50):.1f} / {np.percentile(lat,95):.1f}',
         f'{int(np.sum(np.array(lat)>200.))}/{len(lat)}']
        for mode in ('sustained','ar1') for m in MAIN
        for lat in [[float(r['latency_ms']) for r in plans['s4'] if r['variant']==mode and r['point']==m]]])
    timing=table(['Group','Cases','Workers','Elapsed (s)','Total CPU (s)'],[
        [k,info['cases'],info['workers'],v(info['wall_s']),v(info['worker_cpu_s'])]
        for k in ('s2','s3','s4') for info in [json.loads((out/f'{k}_run.json').read_text())]])
    witnesses=json.loads((out/'witness_only.json').read_text())
    min_witness=min(x['minimum_truth_clearance_lower_m'] for x in witnesses)
    max_time=max(x['passage_upper_s'] for x in witnesses)
    peak=max(x['max_absolute_state_XY_difference_m'] for x in invariance)
    contact_counts=Counter((r['variant'],r['point'],r['phase']) for r in contacts)
    contact_table=table(['Noise','Operating point','Phase at first contact','Layouts'],[
        [mode,point,phase,count] for (mode,point,phase),count in sorted(contact_counts.items())])
    report=f"""# S2-S4

{timing}

## S2

{meta['admitted']} of {meta['generated_draws']} proposals admitted.
Minimum witness clearance bound {min_witness:.5f} m, maximum passage time bound {max_time:.3f} s.

{main_table}

### Blocked anchors

{a_stop}

### Paired differences and 95% intervals

{paired}

{boot}

{decisions}

## S3

Maximum position difference for B4: {peak:.6g} m.

{ft}

{st}

## S4

{nt}

{nw}

{contact_table}
"""
    (out/'report.md').write_text(report,encoding='utf-8')
    print('S2')
    print(main_table)
    print('PAIR')
    print(boot)
    print('S3')
    print(ft)
    print('S4')
    print(nt)
