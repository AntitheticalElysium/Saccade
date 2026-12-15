"""Standalone scientific figure from the saved evaluation statistics."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from shared import HERE,OUT,write,pins

def run():
    spatial=json.loads((OUT/'scores.json').read_text());matched=json.loads((OUT/'matched_scores.json').read_text());assert matched['complete']
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.facecolor':'white'})
    fig,(ax,bx)=plt.subplots(1,2,figsize=(12.5,5.6),gridspec_kw={'width_ratios':[1,1.2]})
    arms=['D_parent_ref','ic_s1','ic_s2','pi_s1','pi_s2','pi_enter_s1','pi_enter_s2']
    labels=['D','IC 1','IC 2','PI 1','PI 2','PI_ENTER 1','PI_ENTER 2']
    colors=['#65717e','#c1882b','#c1882b','#247ba0','#247ba0','#168275','#168275']
    for i,(name,color) in enumerate(zip(arms,colors)):
        v=spatial['summary']['recursive/'+name]['all']['real_mob_sequence_ES_H16']
        ax.errorbar(v['mean'],i,xerr=[[v['mean']-v['low']],[v['high']-v['mean']]],fmt='o',color=color,capsize=3,lw=1.5)
    ax.set_yticks(range(len(labels)),labels);ax.invert_yaxis()
    ax.axvline(spatial['summary']['empty_root_health']['all']['real_mob_sequence_ES_H16']['mean'],color='#999999',linestyle='--',lw=1,label='Empty map')
    ax.axvline(spatial['summary']['copy_root']['all']['real_mob_sequence_ES_H16']['mean'],color='#999999',linestyle=':',lw=1,label='Exact root map copied')
    ax.set_xlabel('Joint H16 mob-location energy score (lower is better)');ax.set_title('Spatial forecasts improve',loc='left',weight='bold');ax.legend(loc='lower right',frameon=False,fontsize=8)
    y=np.arange(5)
    for q,offset,color,label in [('teacher',-.13,'#64748b','Real history at each step'),('recursive',.13,'#bc5439','Self-fed from root')]:
        values=[matched['summary'][q+'/'+name]['all']['health_mean_path_MAE'] for name in arms[:5]]
        means=np.array([v['mean'] for v in values]);lo=np.array([v['low'] for v in values]);hi=np.array([v['high'] for v in values])
        bx.errorbar(means,y+offset,xerr=np.stack([means-lo,hi-means]),fmt='o',color=color,capsize=3,lw=1.3,label=label)
    bx.set_yticks(y,labels[:5]);bx.invert_yaxis();bx.set_xlabel('Mean health error across H16 (native health units)')
    base=matched['summary']['observed_decoded_root_copy']['all']['health_mean_path_MAE']['mean']
    local=matched['summary']['observed_decoded_local_copy']['all']['health_mean_path_MAE']['mean']
    bx.axvline(base,color='#999999',linestyle='--',lw=1,label='Copy decoded root health')
    bx.axvline(local,color='#999999',linestyle=':',lw=1,label='Copy latest observed health')
    bx.set_title('Consequences remain difficult',loc='left',weight='bold');bx.legend(loc='upper center',bbox_to_anchor=(.5,-.20),frameon=False,fontsize=8,ncol=2)
    fig.suptitle('Existing frozen spatial world models',x=.05,y=.98,ha='left',weight='bold',fontsize=16)
    fig.text(.05,.025,'200 opened world-DEV episodes; 95% episode-bootstrap intervals. Reader-TEST sensitivity is reported separately.\nReal-history predictions receive new observations at every step; their advantage includes reduced uncertainty. No actor result is shown.',fontsize=8.5,color='#475569')
    fig.tight_layout(rect=[.025,.19,1,.93],w_pad=3)
    fig.savefig(OUT/'candidate_assessment.png',dpi=200);fig.savefig(OUT/'candidate_assessment.svg');plt.close(fig)
    write(OUT/'figure_sources.json',dict(source_sha256=pins([HERE/'plot_results.py',OUT/'scores.json',OUT/'matched_scores.json'])))

if __name__=='__main__':run()
