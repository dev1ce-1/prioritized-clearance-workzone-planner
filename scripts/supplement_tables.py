"""Supplementary results by cohort."""
import json
from collections import Counter

from scripts.benchmark_analysis import avg, med, metric, read
from scripts.benchmark_tables import CT, interval, table, v
from scripts.benchmark_analysis import STATUS


def render(out,config,main,stop,boot,contingency,flip,s3,b3_post,braking,ordinary,rejections):
    freeze=json.loads((out/'b3_eff_frozen.json').read_text())
    rule=freeze['selection_rule']
    ref=metric(read(out/'b3_reference_by_gate.csv'),'mean_directed_reference_change_cm')
    dev_table=table(['Tracking weight','Completions','Reversals / decisive gates','Mean shift away from original H (cm)',
                     'Max lateral jerk RMS (m/s^3)','Rapid steering reversals','Emergency brakes','Mean original-label deficit (cm)'],[
        [v(r['weight'],4),f"{r['success']}/{r['trials']}",f"{r['flipped_gates']}/{r['decisive_gates']}",
         v(float(r['directed_mean_cm'])),v(float(r['max_lateral_jerk_rms'])),r['rapid_steer_reversals'],
         r['emergency'],v(float(r['original_mean_D_H_cm']))] for r in read(out/'b3_development_scan.csv')])
    m=table(['Cohort','Method','n',*CT,'Mean / median deficit (cm)','Mean / median passage (s)',
             'Median long. / lat. jerk RMS (m/s^3)','Continuations / emergency brakes','P50/P95 (ms)','Over 200 ms'],[
        [label,r['point'],r['n'],*[r[k] for k in STATUS],
         v(r['mean_D_H_success_cm'])+' / '+v(r['median_D_H_success_cm']),
         v(r['mean_passage_success_s'])+' / '+v(r['median_passage_success_s']),
         v(r['median_jerk_lon_rms'])+' / '+v(r['median_jerk_lat_rms']),
         f"{r['continue_prev']} / {r['emergency_brake']}",v(r['P50_ms'],1)+' / '+v(r['P95_ms'],1),
         f"{r['deadline_misses']}/{r['replans']}"] for label,subset in (('Feasible',main),('Blocked',stop)) for r in subset])
    ct=table(['Cohort','Comparator','Layouts','Both completed','Ours only','Comparator only','Neither completed'],[
        [r[k] for k in ('cohort','opponent','n','both_success','ours_only','opponent_only','both_fail')]
        for r in contingency])
    pairs=[]
    for r in contingency:
        d,t=[x for x in boot if x['cohort']==r['cohort'] and x['opponent']==r['opponent']]
        pairs.append([r['cohort'],r['opponent'],d['eligible'],interval(d,'mean'),interval(d,'median'),
                      interval(t,'mean'),interval(t,'median')])
    ci=table(['Cohort','Comparator','n','Mean deficit difference [95% CI] (cm)','Median deficit difference [95% CI] (cm)',
              'Mean time difference [95% CI] (s)','Median time difference [95% CI] (s)'],pairs)

    ff=[]
    for method in ('Ours 0','B3 0.01','B3_eff'):
        rows=[r for r in flip if r['point']==method and r['triple_success']]
        decisive=[r for r in rows if r['decisive']]
        flipped=[r for r in decisive if r['flipped']]
        ff.append([method,len({r['base_id'] for r in rows}),f'{len(flipped)}/{len(decisive)}',
                   sum(r['away_of_original_H_difference_m']>0 for r in flipped),
                   v(avg([r['away_of_original_H_difference_m']*100 for r in rows])),
                   v(med([r['mirror_residual_rms_m']*100 for r in rows]))])
    f=table(['Method','Joint completions out of 20','Reversals / decisive gates','Correct reversals',
             'Mean shift away from original H (cm)','Median mirror RMS (cm)'],ff)
    u=table(['Method','Labels','Completions out of 20','Collisions','Hard-margin intrusions','Mean deficit on completions (cm)'],[
        [r['point'],r['variant'],r['success'],r['collision'],r['hard_intrusion'],v(r['mean_D_H_success_cm'])]
        for r in s3])
    br=table(['Method','Continuations','Certified emergency brakes','Uncertified emergency brakes','Median / P95 brakes per trial'],[
        [r['point'],r['continue_prev'],r['certified_emergency'],r['uncertified_emergency'],
         v(r['emergency_count_median'],1)+' / '+v(r['emergency_count_P95'],2)] for r in braking])
    o=table(['Method','Cohort','Observed runs','All L windows traversed','Mean / median deficit (cm)',
             'Mean / P10 minimum clearance (cm)'],[
        [r['point'],r['cohort'],r['entered_ordinary_windows'],r['all_ordinary_windows'],
         v(r['mean_D_L_cm'])+' / '+v(r['median_D_L_cm']),
         v(r['mean_min_L_clearance_cm'])+' / '+v(r['P10_min_L_clearance_cm'])] for r in ordinary])
    cert=max(r['max_certificate_gap_cm'] for r in ordinary)
    reason=Counter(r['new_candidate_reason'] for r in rejections)
    no_prev=sum(r['continuation_reason']=='no_previous_trajectory' for r in rejections)
    g1,g2,gg=[avg(metric(b3_post,'delta_'+k)) for k in ('D_H1_exec_cm','D_H2_exec_cm','D_H_exec_cm')]
    qualified='Yes' if freeze['qualified'] else 'No, fallback selected'
    threshold=config['selection_protocol']['margin_definitions']['meaningful_personnel_deficit_reduction_strictly_above_cm']
    info=[json.loads((out/(k+'_run.json')).read_text()) for k in ('development','s2','s3')]
    summary=f"""# Supplement

## Development

B3 weight {freeze['weight']:.8g}, selection criteria met: {qualified}.
Reference shifts range from {min(ref):.2f} to {max(ref):.2f} cm.

{dev_table}

## S2

{m}

{ct}

{ci}

Mean deficit changes for B3 10 relative to B3 0.01 (cm): {g1:+.2f} at gate 1, {g2:+.2f} at gate 2, {gg:+.2f} for the maximum.
The deficit reduction threshold is {threshold} cm.

## S3

{f}

{u}

## Clearance and braking

{o}

{br}

Maximum certificate gap: {cert:.5f} cm.
First braking events by candidate rejection reason: {dict(reason)}.
Events without a prior trajectory: {no_prev}.
Development, S2 and S3 trial counts: {', '.join(str(r['cases']) for r in info)}.
"""
    (out/'report.md').write_text(summary,encoding='utf-8')
    print(m)
    print(ci)
    print(f)
    print(br)
