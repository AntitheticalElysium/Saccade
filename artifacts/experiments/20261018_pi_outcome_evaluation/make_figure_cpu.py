"""Scientific summary of the fixed plain-PI assay; CPU and saved scores only."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ.setdefault('MPLCONFIGDIR','/tmp/pi-outcome-matplotlib')
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from common import *

def run():
    x=json.loads((OUT/'scores.json').read_text());assert x['complete']
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':160})
    fig,axs=plt.subplots(2,2,figsize=(12,8.2),layout='constrained')
    colors={'D_parent_ref':'#666666','pi_s1':'#2379ad','pi_s2':'#b45125'}
    labels={'D_parent_ref':'D parent','pi_s1':'PI seed 1','pi_s2':'PI seed 2'}
    def get(name,seed,H,metric):
        M=1 if name=='D_parent_ref' else 8
        return x['summary'][f'{name}/post_r{seed}/calibrated/M{M}/H{H}']['all'][metric]
    for col,metric,title,ylabel in [(0,'excess_Brier','A  H16 probability error','Excess Brier (lower is better)'),
            (1,'expected_safe','B  H16 first-action choice','Expected survival under fixed continuation')]:
        ax=axs[0,col]
        for i,name in enumerate(NAMES):
            for j,seed in enumerate(READER_SEEDS):
                v=get(name,seed,16,metric);xx=i+(j-.5)*.15
                ax.errorbar(xx,v['mean'],yerr=[[v['mean']-v['low']],[v['high']-v['mean']]],
                    fmt='o' if j==0 else 's',color=colors[name],capsize=3,markersize=6,
                    markerfacecolor=colors[name] if j==0 else 'white')
        ax.set(xticks=range(3),xticklabels=[labels[n] for n in NAMES],title=title,ylabel=ylabel)
        ax.grid(axis='y',alpha=.18)
    for label,style,color in [('no_death','--','#888888'),('FIT_action_hazard',':','#634a8b')]:
        v=x['summary'][f'baseline/{label}/H16']['all']['expected_safe']['mean']
        axs[0,1].axhline(v,ls=style,color=color,lw=1.2,label='Uniform ties' if label=='no_death' else 'TRAIN action-only hazard')
    axs[0,1].legend(fontsize=8,loc='lower left')
    hs=[1,4,8,16]
    for name in NAMES:
        for j,seed in enumerate(READER_SEEDS):
            style='-' if j==0 else '--';marker='o' if j==0 else 's'
            for ax,metric in [(axs[1,0],'predicted_death_mean'),(axs[1,1],'sleep_minus_noop_prediction')]:
                vs=[get(name,seed,H,metric) for H in hs]
                ax.plot(hs,[v['mean'] for v in vs],ls=style,marker=marker,color=colors[name],
                    label=labels[name]+f' / reader {seed}')
    for ax,metric,title,ylabel in [(axs[1,0],'true_death_mean','C  Overall death probability','Mean P(dead by horizon)'),
            (axs[1,1],'sleep_minus_noop_truth','D  Action-specific SLEEP effect','P(dead | SLEEP) − P(dead | NOOP)')]:
        vs=[get('D_parent_ref',191,H,metric) for H in hs]
        ax.plot(hs,[v['mean'] for v in vs],color='black',lw=2.2,label='Simulator P32')
        ax.fill_between(hs,[v['low'] for v in vs],[v['high'] for v in vs],color='black',alpha=.10)
        ax.set(xticks=hs,xlabel='Imagined horizon',ylabel=ylabel,title=title)
        ax.grid(axis='y',alpha=.18)
    axs[1,0].legend(fontsize=7.8,ncols=2,loc='upper left')
    axs[1,1].axhline(0,color='#aaaaaa',lw=.8)
    fig.suptitle('Plain PI vs D: native outcome readers on frozen imagination',fontsize=14)
    fig.supxlabel('200 opened DEV roots / 143 episodes · 17 first actions · H16 · 15 real context frames\n'
        'PI: 8 futures; D: point future. Circles/squares: two fixed reader seeds. Bars/shading: episode-cluster 95% intervals.\n'
        'Readouts fit and calibrated only on TRAIN. Offline diagnostic; no actor trained.',fontsize=9)
    path=OUT/'outcome_summary.png';fig.savefig(path,dpi=180);fig.savefig(OUT/'outcome_summary.pdf');plt.close(fig)
    write(OUT/'figure_sources.json',dict(source_sha256=pins([HERE/'make_figure_cpu.py',OUT/'scores.json',OUT/'outcome_summary.png',OUT/'outcome_summary.pdf'])))
    print(path,flush=True)

if __name__=='__main__':run()
