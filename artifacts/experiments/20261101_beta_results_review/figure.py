"""Saved evidence only: figures and concise S1/decoder readings, no model changes."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
F = ROOT / 'artifacts/experiments/20261030_p1_guided'
B = ROOT / 'artifacts/experiments/20261101_beta_tsp'
load = lambda p: json.loads(p.read_text())


def main():
    audit = load(HERE/'audit.json')
    summary = load(B/'readings/codex_summary.json')
    extra = {'note': 'Probe-seed means below are descriptive; world seed is fixed. No new probe fitting.'}
    for name, p in [('p1f', F/'run/s1/results.json'), ('beta', B/'run/s1/results.json')]:
        s = load(p)
        extra[name] = {'perception': {}, 'belief': {}}
        for ring in ('day_r1_2', 'day_r1_4', 'night_r1_2', 'night_r1_4'):
            extra[name]['perception'][ring] = {
                k: {'probe_values': [x[ring][k]['est'] for x in s['s1_1']['trained']],
                    'mean': float(np.mean([x[ring][k]['est'] for x in s['s1_1']['trained']]))}
                for k in ('presence_recall', 'presence_precision', 'recall_zombies', 'recall_cows', 'recall_skeletons', 'recall_arrows')}
        for k, rows in s['s1_2'].items():
            extra[name]['belief'][k] = {
                'mean_achievement_ap': float(np.mean([r['ap'] for x in rows for r in x['achievements']])),
                'mean_hud_exact': float(np.mean([r['est'] for x in rows for r in x['hud_exact']]))}
    extra['render'] = {}
    a, b = load(F/'readings/render_p1f.json'), load(B/'readings/render_beta.json')
    for path in ('tsp', 'rec'):
        extra['render'][path] = {k: {'p1f': v, 'beta': b['trained'][path][k]}
                                 for k, v in a['trained'][path].items() if k in b['trained'][path]}
    (HERE/'extra_readings.json').write_text(json.dumps(extra, indent=2)+'\n')

    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, ax = plt.subplots(2, 2, figsize=(12, 8.4), constrained_layout=True)
    old, new, reference = '#485a70', '#dc7e36', '#318873'
    n = audit['night_noise']['means']
    ax[0,0].bar(['Pre-F reference*', 'P1-F', 'Beta TSP'], [n['original'], n['p1f'], n['beta']], color=[reference, old, new])
    ax[0,0].set(title='A. Less night static in periphery tokens', ylabel='Variance under repeated renders')
    ax[0,0].text(.98,.96, 'Beta / P1-F = 0.833\n95% panel interval: 0.820–0.845', ha='right', va='top', transform=ax[0,0].transAxes)

    s = summary['sampler']; names = ['zombies','cows','skeletons','arrows']; xx = np.arange(4); width=.25
    # Real-reader reference is checkpoint-specific; show both instead of silently using one.
    for dx, name, color in [(-width,'p1f10',old),(width,'beta10',new)]:
        ax[0,1].bar(xx+dx/2,[s[name]['euler_3_churn_1']['count'][k] for k in names],width,color=color,label=name.replace('10',''))
    for i,k in enumerate(names):
        for dx,name in [(-width/2,'p1f10'),(width/2,'beta10')]:
            ax[0,1].plot(i+dx,s[name]['real_count'][k],marker='_',ms=17,color=reference,mew=2)
    ax[0,1].set(xticks=xx,xticklabels=['Zombie','Cow','Skeleton','Arrow'],ylabel='Mean visible count',title='B. Production sampling: mixed entity changes')
    ax[0,1].plot([],[],marker='_',ms=13,color=reference,ls='',label='Reader on real')
    ax[0,1].legend(frameon=False,fontsize=8)

    names = ['Table reward\nrandom gaze', 'Wake-up reward\nrandom gaze', 'Death\nguided gaze']
    specs=[('random','ach_PLACE_TABLE','unlock_p'),('random','ach_WAKE_UP','unlock_p'),('guided','risky','term_p')]
    for i,(policy,cls,metric) in enumerate(specs):
        z=audit['interface'][policy][cls]
        for dx,name,color in [(-.13,'p1f',old),(.13,'beta',new)]:
            yy=[100*z[name][q][metric]['est'] for q in ('rec_head','gen')]
            ax[1,0].plot([i+dx,i+dx],yy,color=color,lw=2)
            ax[1,0].plot(i+dx,yy[0],marker='o',mfc='white',mec=color,ms=7)
            ax[1,0].plot(i+dx,yy[1],marker='o',color=color,ms=7)
        rec=z['p1f']['recorded']['term_p' if metric=='term_p' else 'event']['est']*100
        ax[1,0].plot([i-.35,i+.35],[rec,rec],color=reference,lw=1.5)
    ax[1,0].set(xticks=range(3),xticklabels=names,ylim=(-4,105),ylabel='Mean predicted probability (%)',title='C. Separate real-evidence and generated-input failures')
    ax[1,0].legend(handles=[Line2D([],[],marker='o',mfc='white',color=old,ls='',label='Head on real'),
                            Line2D([],[],marker='o',color=old,ls='',label='Generated pipeline'),
                            Line2D([],[],color=reference,label='Recorded event rate')],
                   frameon=True,loc='upper right',fontsize=8)

    cc=summary['counters']; xx=np.arange(2)
    for j,(name,col) in enumerate([('p1f10',old),('beta10',new)]):
        for i,kind in enumerate(('wood','drink')):
            yy=[cc[name][g][kind]['verified_correct']['mean']*100 for g in ('rule','cover')]
            ax[1,1].plot([i-.2+j*.4]*2,yy,color=col,lw=2)
            ax[1,1].plot(i-.2+j*.4,yy[0],marker='o',color=col,ms=7)
            ax[1,1].plot(i-.2+j*.4,yy[1],marker='s',mfc='white',mec=col,ms=7)
    ax[1,1].set(xticks=xx,xticklabels=['Wood','Drink'],ylim=(0,105),ylabel='Verified correct generated digit (%)',title='D. Same visible counter, different crop: gate persists')
    ax[1,1].legend(handles=[Line2D([],[],marker='o',color=old,ls='',label='Rule crop'),
                            Line2D([],[],marker='s',mfc='white',color=old,ls='',label='Other covering crop')],
                   loc='center',frameon=True,fontsize=9)
    fig.suptitle('One matched full-training comparison: beta TSP versus P1-F\nOne world seed; panels use different declared populations and are not a causal decomposition.',fontsize=13)
    fig.savefig(HERE/'evidence.png',dpi=180)
    fig.savefig(HERE/'evidence.pdf')
    plt.close(fig)
    print('saved extra_readings.json, evidence.png, evidence.pdf')


if __name__=='__main__':main()
