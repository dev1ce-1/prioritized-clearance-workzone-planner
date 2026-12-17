"""Benchmark figures and source tables."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from scripts.run_anchors import save_csv
from scripts.benchmark_analysis import interpolate

BLUE='#0072B2'
ORANGE='#B34F00'
GREEN='#15734C'
INK='#202020'
GRAY='#D2D8DE'
POINT_STYLE={
    'B1':(BLUE,'o'), 'B4 0':(ORANGE,'s'), 'B4 0.2':(ORANGE,'D'), 'B4 0.4':(ORANGE,'v'),
    'B3 0.01':(GREEN,'^'), 'B3 10':(GREEN,'P'), 'Ours 0':(INK,'X'), 'Ours 0.03':(INK,'*'),
}
MAIN=('B1','B4 0.2','B3 0.01','Ours 0')
LS={'B1':'-','B4 0.2':'--','B3 0.01':'-.','Ours 0':':'}


def polish(ax):
    ax.spines[['right','top']].set_visible(False)
    ax.grid(axis='y',color=GRAY,lw=.65)
    ax.set_axisbelow(True)


def export(fig,out,stem,data,caption):
    png=out/(stem+'.png')
    pdf=out/(stem+'.pdf')
    fig.savefig(png,dpi=360,facecolor='white')
    fig.savefig(pdf,facecolor='white')
    plt.close(fig)
    with Image.open(png) as im:
        assert min(im.size)>1200 and im.getchannel('A').getextrema()==(255,255)
        return dict(figure=stem,source_csv=data,alt_text=caption,width_px=im.width,height_px=im.height,
                    dpi=im.info.get('dpi'),formats=['PNG','PDF'],matplotlib=matplotlib.__version__)


def pareto_panel(out,rows):
    fig,ax=plt.subplots(figsize=(8.2,5.55),constrained_layout=True)
    data=[r for r in rows if r['mean_common_D_H_cm'] is not None]
    connected=[r for r in data if r['point'].startswith('B4')]
    if connected:
        ax.plot([r['success_pct'] for r in connected],[r['mean_common_D_H_cm'] for r in connected],
                color=ORANGE,ls='--',lw=1.2,alpha=.7)
    for r in data:
        point=r['point']
        color,m=POINT_STYLE[point]
        ax.scatter(r['success_pct'],r['mean_common_D_H_cm'],s=64,c=color,marker=m,edgecolors='white',
                   linewidths=.55,label=f"{point}  (n={r['common_success_n']})",zorder=3)
    if not data:
        ax.text(.5,.5,'No layout was solved by all eight operating points',transform=ax.transAxes,
                ha='center',va='center')
    else:
        ax.legend(loc='upper left',bbox_to_anchor=(1.015,1),frameon=False,title='Deficit denominator',fontsize=9)
    if data:
        min_x=min(r['success_pct'] for r in data)
        d_min=min(r['mean_common_D_H_cm'] for r in data)
        d_max=max(r['mean_common_D_H_cm'] for r in data)
        ax.set(xlim=(max(0.,5.*np.floor((min_x-1.)/5.)),102.),
               ylim=(max(0.,5.*np.floor((d_min-1.)/5.)),5.*np.ceil((d_max+2.)/5.)))
    ax.set(xlabel='Primary success on 100 certified layouts (%)',
           ylabel='Mean executed worker deficit (cm)\nFixed all-method successful subset')
    polish(ax)
    save_csv(out/'fig_main_pareto.csv',rows)
    return export(fig,out,'fig_main_pareto',['fig_main_pareto.csv'],
                  'Success rates over 100 S2 base layouts. Deficit means are computed on one common subset '
                  'solved by all eight operating points, with the subset size in the legend.')


def diff_panel(out,rows,stats):
    comparisons=('B3 0.01','B4 0.2','B1')
    fig,ax=plt.subplots(figsize=(8.2,4.1),constrained_layout=True)
    ax.axvline(0.,color='#4C4C4C',lw=1.15,ls='--')
    ax.axvline(-2.,color='#848484',lw=1.,ls=':')
    labels=[]
    d_stats=[r for r in stats if r['metric']=='delta_D_H_cm']
    for i,m in enumerate(comparisons):
        subset=[r for r in rows if r['opponent']==m]
        summary=next(x for x in d_stats if x['opponent']==m)
        color,_=POINT_STYLE[m]
        values=np.asarray([r['delta_D_H_cm'] for r in subset])
        if len(values):
            y=i-.13+.23*(np.arange(len(values))*.61803398875%1.-.5)
            ax.scatter(values,y,s=16,c=color,alpha=.44,linewidths=.25,edgecolors='white')
            mean,lo,hi=[summary[k] for k in ('mean','mean_lo','mean_hi')]
            ax.errorbar(mean,i+.20,xerr=[[mean-lo],[hi-mean]],fmt='D',ms=6,c=color,
                        capsize=4,lw=1.6,zorder=4)
        labels.append(f'{m}  (n={summary["eligible"]})')
    ax.set(yticks=range(len(labels)),yticklabels=labels,ylim=(-.48,2.55),
           xlabel='Executed deficit difference, Ours 0 minus baseline (cm)',
           title='Paired layouts and bootstrap 95% intervals for the mean')
    ax.set_axisbelow(True)
    ax.invert_yaxis()
    ax.spines[['right','top']].set_visible(False)
    ax.grid(axis='x',color=GRAY,lw=.6)
    save_csv(out/'fig_s2_paired_diff.csv',rows)
    save_csv(out/'fig_s2_paired_diff_summary.csv',stats)
    return export(fig,out,'fig_s2_paired_diff',['fig_s2_paired_diff.csv','fig_s2_paired_diff_summary.csv'],
                  'Each dot is a jointly successful S2 layout. Diamonds and intervals are the paired '
                  'mean and 95% percentile bootstrap interval. Negative favors Ours.')


def semantic_panels(out,rows,layouts,traj):
    exemplar_ids=[r['base_id'] for r in rows if r['point']=='Ours 0' and r['flipped']]
    base=exemplar_ids[0] if exemplar_ids else layouts[0]['name']
    l=next(x for x in layouts if x['name']==base)
    fig,(ax,cx)=plt.subplots(2,1,figsize=(8.4,7.2),constrained_layout=True,
                             gridspec_kw={'height_ratios':[1.8,1.2]})
    raw=[]
    for point,variants,basecolor in [
        ('Ours 0',('original','swapped'),BLUE),('B3 0.01',('original','swapped'),GREEN),
        ('B4 0.2',('original',),INK)]:
        for variant in variants:
            a=traj[base,point,variant]
            style='--' if variant=='swapped' else ':' if point=='B4 0.2' else '-'
            label=point+' '+('reference' if point=='B4 0.2' else variant)
            ax.plot(a[:,0],a[:,1],ls=style,color=basecolor,lw=1.52,label=label)
            raw.extend(dict(base_id=base,point=point,variant=variant,s_m=x,y_m=y) for x,y in a)
    for i,gate in enumerate(l['gates'],1):
        ax.axvspan(gate['s_start_m'],gate['s_end_m'],alpha=.65,color='#EBEFF1',zorder=-1)
        ax.text((gate['s_start_m']+gate['s_end_m'])/2,.96,f'Gate {i}',
                transform=ax.get_xaxis_transform(),ha='center',va='top',fontsize=8)
    fig.suptitle(f'Label-only swap, fixed layout {base}',fontsize=12)
    ax.set(xlabel='Rear-axle station (m)',ylabel='Lateral position (m)')
    ax.legend(ncol=3,loc='lower left',bbox_to_anchor=(0,1.015),frameon=False,fontsize=8)
    ax.margins(y=.18)
    ids=[x['name'] for x in layouts]
    flips=[]
    for m,color,marker,dx in [('Ours 0',BLUE,'D',-.13),('B3 0.01',GREEN,'^',.13)]:
        for i,k in enumerate(ids):
            group=[r for r in rows if r['base_id']==k and r['point']==m]
            elig=[r for r in group if r['decisive']]
            nf=sum(r['flipped'] for r in elig)
            flips.append(dict(base_id=k,point=m,decisive_gates=len(elig),flipped_gates=nf,
                              flip_fraction=nf/len(elig) if elig else None))
            cx.scatter(i+dx,nf/len(elig) if elig else -.18,c=color,s=30,
                       marker=marker if elig else 'x',label=m if i==0 else None)
    cx.axhline(-.075,color=GRAY,lw=.9)
    cx.set(ylim=(-.29,1.12),yticks=[-.18,0.,.5,1.],yticklabels=['No eligible','0','1/2','1'],
           xticks=np.arange(20),xticklabels=[str(i+1) for i in range(20)],
           xlabel='Paired base layout (first 20 S2 layouts)',
           ylabel='Fraction of decisive\ngates that flipped')
    cx.legend(loc='lower center',bbox_to_anchor=(.5,1.015),ncol=2,frameon=False)
    polish(ax)
    polish(cx)
    save_csv(out/'fig_s3_counterfactual_trajectories.csv',raw)
    save_csv(out/'fig_s3_counterfactual_flips.csv',flips)
    save_csv(out/'fig_s3_counterfactual_gate_source.csv',rows)
    return export(fig,out,'fig_s3_counterfactual',
                  ['fig_s3_counterfactual_trajectories.csv','fig_s3_counterfactual_flips.csv',
                   'fig_s3_counterfactual_gate_source.csv'],
                  'Top: first eligible Ours flip example, original versus swapped labels on the same geometry. '
                  'Bottom: fraction of decisive gates that reversed relative to the B4 reference for 20 pairs; '
                  'crosses indicate no decisive eligible gate.')


def noise_panels(out,rows):
    modes=('clean','sustained','ar1')
    fig,axs=plt.subplots(2,2,figsize=(9.1,6.5),sharex=True,constrained_layout=True)
    panes=[('primary_success_pct','Primary success (%)'),('collision_rate_pct','Collision (%)'),
           ('hard_intrusion_rate_pct','Hard-margin intrusion (%)'),
           ('mean_D_H_success_cm','Successful-trial worker deficit (cm)')]
    for ax,(key,ylabel) in zip(axs.flat,panes):
        for method in MAIN:
            bar=[next(r for r in rows if r['mode']==k and r['point']==method) for k in modes]
            color,m=POINT_STYLE[method]
            y=[np.nan if r[key] is None else r[key] for r in bar]
            ax.plot(range(len(modes)),y,c=color,marker=m,ls=LS[method],ms=5,lw=1.45,label=method)
        ax.set(ylabel=ylabel,ylim=(0,104 if key.endswith('_pct') else None))
        polish(ax)
    for ax in axs[-1]:
        ax.set(xticks=range(3),xticklabels=['Clean','Sustained shift','AR(1) jitter'])
    axs[0,0].legend(ncol=2,loc='lower left',frameon=False,fontsize=8)
    save_csv(out/'fig_s4_noise.csv',rows)
    return export(fig,out,'fig_s4_noise',['fig_s4_noise.csv'],
                  'The same 20 base layouts and noise traces are replayed for four methods. Rates use all 20. '
                  'The deficit panel uses successes only; gaps mean no successful path.')


def figures_all(out,pareto,raw,stats,contrasts,layouts,traj,s4):
    with matplotlib.rc_context({'font.family':'DejaVu Sans','font.size':10,'pdf.fonttype':42,
                                'axes.labelcolor':INK,'text.color':INK}):
        report=[pareto_panel(out,pareto),diff_panel(out,raw,stats),
                semantic_panels(out,contrasts,layouts,traj),noise_panels(out,s4)]
    (out/'figure_manifest.json').write_text(json.dumps(report,indent=2))
