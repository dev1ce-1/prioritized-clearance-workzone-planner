"""Development plots and outcome tables."""
import csv
import json
from collections import Counter

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

METHODS=('B1','B4','B3','Ours')
LOOK=dict(B1=('#0072B2','o','-'), B4=('#B24F00','s','--'),
          B3=('#14744D','^','-.'), Ours=('#282828','D',':'))
LABEL=dict(L2='L2 7 m',L2_gap_9='L2 9 m',L1='L1 8 m',
           S1_single_gate='Single gate',L5='L5 wide gates',S1_far_same_side='Distant same-side H')
STATUS=dict(primary_success='Pass',false_rejection='False rejection',correct_stop='Correct stop',
            collision='Collision',hard_margin_violation='Hard-margin intrusion',timeout='Timeout')


def table(headers,rows):
    return '\n'.join('| '+' | '.join(str(x) for x in r)+' |' for r in
                     [headers,['---']*len(headers),*rows])


def f(x,n=2):
    return '-' if x is None or x=='' else format(float(x),f'.{n}f')


def cell(r):
    if r['status']!='primary_success':
        return STATUS[r['status']]
    return f(r['D_H_exec_cm'])+' / '+f(r['passage_s'])


def timing(rows):
    z=np.array([float(r['latency_ms']) for r in rows])
    return f(np.percentile(z,50),1)+' / '+f(np.percentile(z,95),1)


def export(fig,out,name,data,altern):
    png=out/(name+'.png')
    fig.savefig(png,dpi=300,facecolor='white')
    fig.savefig(out/(name+'.pdf'),facecolor='white')
    plt.close(fig)
    with Image.open(png) as im:
        return dict(file=png.name,formats=['PNG','PDF'],pixel_dimensions=list(im.size),
                    mode=im.mode,dpi=list(im.info.get('dpi',(0.,0.))),data=data,
                    alt_text=altern,matplotlib=matplotlib.__version__)


def plot_gap(out,gap_rows):
    gaps=sorted({r['gap_m'] for r in gap_rows})
    fig,axes=plt.subplots(3,1,figsize=(7.2,7.1),sharex=True,constrained_layout=True,
                          gridspec_kw={'height_ratios':[1.,1.65,1.65]})
    a,b,c=axes
    for y,m in enumerate(METHODS):
        color,marker,style=LOOK[m]
        rows=sorted([r for r in gap_rows if r['method']==m],key=lambda r:r['gap_m'])
        ok=np.array([r['primary_success'] for r in rows])
        dx=np.array(gaps)
        a.plot(dx[ok],np.full(ok.sum(),y),linestyle='none',marker=marker,color=color,ms=5)
        a.plot(dx[~ok],np.full((~ok).sum(),y),linestyle='none',marker='x',color=color,ms=6,mew=1.4)
        b.plot(gaps,[r['D_H_exec_cm'] if r['primary_success'] else np.nan for r in rows],
               color=color,marker=marker,ls=style,label=m,ms=4,lw=1.55)
        c.plot(gaps,[r['passage_s'] if r['primary_success'] else np.nan for r in rows],
               color=color,marker=marker,ls=style,ms=4,lw=1.55)
    a.set(yticks=range(len(METHODS)),yticklabels=METHODS,ylim=(-.5,len(METHODS)-.5),
          title='Completed route: method marker   |   Other outcome: x')
    a.invert_yaxis()
    b.set(ylabel='Executed worker deficit (cm)',ylim=(0,None))
    b.legend(ncol=4,loc='lower right',frameon=False)
    c.set(ylabel='Passage time (s)',xlabel='Door-to-door gap (m)',xticks=gaps,ylim=(0,None))
    for ax in axes:
        ax.grid(axis='y',color='#D5DADF',lw=.7)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
    return export(fig,out,'fig_s1_gap_sweep','s1_gap.csv',
                  'S1 L2 gap scan. Top markers show completion or failure per method and gap.'
                  ' Lower panels show executed deficit and passage time only for successes.')


def plot_speed(out,rows):
    fig,ax=plt.subplots(figsize=(7.2,3.9),constrained_layout=True)
    x=[r['sigma_m'] for r in rows]
    configs=(
        ('v_curvature_pointwise_cap_mps','Curvature cap','#929292',':',1.2),
        ('v_full_pointwise_cap_mps','Curvature + steering-rate cap','#505050','-.',1.05),
        ('v_local_curvature_mps','Local curvature, actuator-limited','#B24F00','--',1.4),
        ('v_local_all_mps','Local full cap, actuator-limited','#14744D','--',1.35),
        ('v_qp_mps','Brake-preview QP','#0072B2','-',1.9))
    for key,label,color,style,width in configs:
        ax.plot(x,[r[key] for r in rows],color=color,label=label,ls=style,lw=width)
    ax.set(xlabel='Arc length on the frozen path (m)',ylabel='Speed (m/s)',ylim=(0,6.4))
    ax.grid(axis='y',color='#D5DADF',lw=.7)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.legend(loc='lower right',frameon=True,fontsize=8,ncol=1)
    return export(fig,out,'fig_frozen_speed','frozen_speed.csv',
                  'Fixed L2 7 m path, local speed responses and the brake-preview QP on the same arc-length axis.')


def plot_budget(out,rows):
    fig,axes=plt.subplots(3,1,figsize=(6.9,6.8),sharex=True,constrained_layout=True,
                          gridspec_kw={'height_ratios':[1.,1.45,1.55]})
    labels={'L2':'L2, 7 m','L2_gap_9':'L2, 9 m','L1':'L1, 8 m'}
    for index,(name,label) in enumerate(labels.items()):
        color,marker,ls=LOOK[METHODS[index]]
        data=sorted([r for r in rows if r['layout']==name],key=lambda r:int(r['parameter']))
        tiers=np.asarray([int(r['parameter']) for r in data])
        ok=np.asarray([r['primary_success']=='True' for r in data])
        axes[0].plot(tiers[ok],np.full(ok.sum(),index),ls='none',marker=marker,color=color)
        axes[0].plot(tiers[~ok],np.full((~ok).sum(),index),ls='none',marker='x',color=color)
        axes[1].plot(tiers,[float(r['D_H_exec_cm']) if pass_ else np.nan for r,pass_ in zip(data,ok)],
                     ls=ls,marker=marker,color=color,label=label)
        axes[2].plot(tiers,[float(r['P95_ms']) for r in data],ls=ls,marker=marker,color=color)
    axes[0].set(yticks=range(len(labels)),yticklabels=list(labels.values()),
                ylim=(-.5,2.5),title='Completed route: layout marker   |   Other outcome: x')
    axes[0].invert_yaxis()
    axes[1].set(ylabel='Executed worker deficit (cm)',ylim=(0,None))
    axes[1].legend(ncol=3,loc='lower right',frameon=False,fontsize=8)
    axes[2].axhline(200.,color='#707070',ls=':',lw=1.)
    axes[2].text(3.1,205.,'200 ms target',fontsize=8,color='#505050')
    axes[2].set(ylabel='Replanning P95 (ms)',xlabel='Nested sampling tier',xticks=[3,5,7,9],ylim=(0,225))
    for ax in axes:
        ax.grid(axis='y',color='#D5DADF',lw=.7)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
    return export(fig,out,'fig_b1_budget','b1_budget.csv',
                  'B1 budget study. The middle panel excludes deficit values from unsuccessful trials.'
                  ' The top panel shows those outcomes explicitly.')


def render(out,cfg,rows,plans,speed,stats,wall):
    groups={name:[r for r in rows if r['family']==name] for name in ('gap','factorial','control','sensitivity')}
    g,fac,ctrl=(groups[k] for k in ('gap','factorial','control'))
    assert (len(g),len(fac),len(ctrl))==(32,24,12)
    budget_source=out/'b1_budget.csv'
    b1=list(csv.DictReader(budget_source.open())) if budget_source.is_file() else []
    manifest=[plot_gap(out,g),plot_speed(out,speed)]
    if b1:
        manifest.append(plot_budget(out,b1))
    for info in manifest:
        assert info['mode'] in ('RGB','RGBA') and min(info['pixel_dimensions'])>1100
    (out/'figure_manifest.json').write_text(json.dumps(manifest,indent=2))
    gap_rows=[]
    for gap in sorted({r['gap_m'] for r in g}):
        row=[gap]
        for m in METHODS:
            row.append(cell(next(r for r in g if r['gap_m']==gap and r['method']==m)))
        gap_rows.append(row)
    frows=[]
    for gap in sorted({r['gap_m'] for r in fac}):
        row=[gap]
        for method in ('B4','Ours'):
            for horizon in (20.,60.):
                row.append(cell(next(r for r in fac if r['gap_m']==gap and r['method']==method and r['lookahead_m']==horizon)))
        frows.append(row)
    extra=sorted(groups['sensitivity'],key=lambda r:r['gap_m'])
    sensitivity_rows=[[r['gap_m'],cell(r)] for r in extra]
    ctrlrows=[]
    for nm in ('S1_single_gate','L5','S1_far_same_side'):
        ctrlrows.append([LABEL[nm],*[cell(next(r for r in ctrl if r['layout']==nm and r['method']==m)) for m in METHODS]])
    budgets=table(['Layout','Budget tier','Outcome','D_H (cm)','Clearance bound (m)','Time (s)','Mean / max samples per cycle','P50/P95 (ms)'],
        [[LABEL[r['layout']],r['parameter'],STATUS[r['status']],
          f(r['D_H_exec_cm']) if r['primary_success']=='True' else '-',
          f(r['min_truth_lower_m'],4),f(r['passage_s']),
          f(r['native_sampled_mean'],1)+' / '+r['native_sampled_max'],
          f(r['P50_ms'],1)+' / '+f(r['P95_ms'],1)] for r in b1]) if b1 else 'No development trials in this directory.'
    timings=[]
    for name in ('gap','factorial','control','sensitivity'):
        for m in METHODS:
            z=[r for r in plans if r['family']==name and r['method']==m]
            points=[r for r in groups[name] if r['method']==m]
            if z:
                timings.append([name,m,len(points),sum(r['primary_success'] for r in points),
                                timing(z),f"{sum(r['deadline_miss'] for r in z)}/{len(z)}"])
    all_t=table(['Group','Method','Trials','Completions','Replan P50/P95 (ms)','Over 200 ms'],timings)
    extra_counts=Counter(x['status'] for x in rows)
    report=f"""# S1

{len(rows)} trials, {len(plans)} replans, {wall:.2f} s elapsed.

{dict(extra_counts)}

## Development

B1 tier {cfg['B1']['budget']}, B3 weight {cfg['B3']['tracking_ratio']:.6g}.

{budgets}

## Clearance deficit (cm) and passage time (s)

{table(['Gap (m)',*METHODS],gap_rows)}

## Relaxation of 0.03 m

{table(['Gap (m)','Deficit (cm) / time (s)'],sensitivity_rows)}

## Controls

{table(['Layout',*METHODS],ctrlrows)}

## Planning horizon

{table(['Gap (m)','B4 20 m','B4 60 m','Ours 20 m','Ours 60 m'],frows)}

## Speed on the fixed path

Minimum clearance bound {stats['minimum_truth_clearance_lower_m']:.6f} m, path deficit {stats['D_H_path_cm']:.2f} cm.
Braking onset (m) for preview, local curvature and local caps: {f(stats['qp_brake_onset_sigma_m'])}, {f(stats['local_curvature_brake_onset_sigma_m'])}, {f(stats['local_all_brake_onset_sigma_m'])}.

## Timing

{all_t}
"""
    (out/'report.md').write_text(report,encoding='utf-8')
    print(table(['Gap (m)',*METHODS],gap_rows))
    print(table(['Gap (m)','B4 20','B4 60','Ours 20','Ours 60'],frows))
    print(all_t)
