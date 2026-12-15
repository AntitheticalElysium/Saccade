"""Paired episode intervals and fixed diagnostic figure from saved, native-model experiments."""
import importlib,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE=Path(__file__).resolve().parent
A=importlib.import_module('artifacts.experiments.20261101_regression_localization.analyze')
E=A.AN.estimate


def absolute(data):
    return {c:{k:E(v,z['ep']) for k,v in z.items() if k.startswith(('real_','gen_','truth_'))}
            for c,z in data.items()}


def main():
    result={'scope':'Paired episode bootstrap conditional on these frozen training seeds. No seed-population interval.',
            'controls':{},'first_step':{},'field':{},'initialization':{}}
    for w in ('p1f','beta'):
        result['controls'][w]={}
        for pol in ('random','guided'):
            base=A.read(HERE/f'controls/{w}_{pol}_native.npz',4)
            z=result['controls'][w][pol]={'native':absolute(base),'refits':{}}
            for train in ('uniform','guided'):
                for seed in (611120,611121):
                    tag=f'{train}_{seed}';stored=f'{"random" if train=="uniform" else train}_{seed}'
                    cur=A.read(HERE/f'controls/{w}_{pol}_{stored}.npz',4)
                    z['refits'][tag]={'absolute':absolute(cur),'delta':A.compare(base,cur)}
            for cl in ('wake9','stay8'):
                p=HERE/f'field/{w}_{pol}_{cl}.npz';raw=np.load(p);ep=raw['ep'].reshape(-1,4)[:,0]
                cols={k:raw[k].reshape(-1,4).mean(1) for k in ('real','production','previous')}
                cols.update({f'field_sigma_{j}':raw['den_raw'][:,i].reshape(-1,4).mean(1)
                             for i,j in enumerate((.1,.377,1,3.5,6.67))})
                result['field'][f'{w}_{pol}_{cl}']={k:E(v,ep) for k,v in cols.items()}
                r=np.load(HERE/f'first_step/{w}_{pol}_{cl}.npz');ep=r['ep'].reshape(-1,4)[:,0]
                u={k:r[k].reshape(-1,4).mean(1) for k in ('real','real_noised_raw','pure_raw','prior_mean_shift_in_noise_sd')}
                u['pure_minus_real_noised']=u['pure_raw']-u['real_noised_raw']
                result['first_step'][f'{w}_{pol}_{cl}']={k:E(v,ep) for k,v in u.items()}
    base=A.read(HERE/'initialization/production.npz',4)
    for p in (HERE/'initialization').glob('*.npz'):
        cur=A.read(p,4);result['initialization'][p.stem]={'absolute':absolute(cur),'delta':A.compare(base,cur)}
    (HERE/'synthesis.json').write_text(json.dumps(result,indent=1)+'\n')

    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(2,2,figsize=(13,9),layout='constrained')
    colors={'p1f':'#4168a9','beta':'#ce683c'}
    ax=axes[0,0];x=np.arange(3);width=.23
    for i,(tag,title) in enumerate((('native','Native'),('uniform_611120','Uniform refit 1'),('uniform_611121','Uniform refit 2'))):
        c=result['controls']['beta']['random'];z=c['native'] if tag=='native' else c['refits'][tag]['absolute']
        vals=[z['table_attempt'][f'{s}_reward_brier_fair']['mean'] for s in ('real','gen')]
        ax.bar(np.arange(2)+(i-1)*width,vals,width,label=title)
    ax.set_xticks([0,1],['Real successor','Generated successor']);ax.set_ylabel('Fair Brier score (lower is better)')
    ax.set_title('A  Table attempts: a readout repair is possible');ax.legend(fontsize=8)

    ax=axes[0,1];x=np.arange(3);width=.18
    for i,(w,cl,title) in enumerate((('p1f','wake9','F: must wake'),('p1f','stay8','F: must stay asleep'),('beta','wake9','Beta: must wake'),('beta','stay8','Beta: must stay asleep'))):
        z=result['first_step'][f'{w}_random_{cl}'];keys=('real','real_noised_raw','pure_raw')
        vals=np.array([z[k]['mean'] for k in keys]);ci=np.array([z[k]['ci95'] for k in keys])
        ax.errorbar(x+(i-1.5)*.06,vals,yerr=np.maximum(0,np.array([vals-ci[:,0],ci[:,1]-vals])),
                    marker='o',linestyle='--' if cl=='stay8' else '-',color=colors[w],label=title,capsize=3)
    ax.set_xticks(x,['Real evidence','Denoise real + noise','Denoise pure noise']);ax.set_ylabel('Linear awake-evidence score')
    ax.set_title('B  The first denoising call loses condition separation');ax.legend(fontsize=8)
    ax.axhline(0,color='grey',lw=.5);ax.axhline(1,color='grey',lw=.5)

    ax=axes[1,0];keys=['production','max5_e32_c0','max20_e32_c0','max20_e8_c0'];xx=np.arange(4)
    for cl,title in [('wake9','Must wake: target 1'),('stay8','Must stay asleep: target 0')]:
        vals=[result['initialization'][k]['absolute'][cl]['gen_reward_pos']['mean'] for k in keys]
        ci=np.array([result['initialization'][k]['absolute'][cl]['gen_reward_pos']['ci95'] for k in keys]);v=np.array(vals)
        ax.errorbar(xx,v,yerr=np.maximum(0,np.array([v-ci[:,0],ci[:,1]-v])),marker='o',capsize=3,label=title)
    ax.set_xticks(xx,['Production','5 / 32 / 0','20 / 32 / 0','20 / 8 / 0']);ax.set_ylim(0,1.02)
    ax.set_xlabel('Terminal noise / Euler steps / churn');ax.set_ylabel('Predicted P(net reward > 0.5)')
    ax.set_title('C  Tested sampler changes trade one error for another');ax.legend(fontsize=8)

    ax=axes[1,1]
    for i,(w,col) in enumerate(colors.items()):
        c=result['controls'][w]['random']['native'];truth=c['sleep_first']['truth_reward']['mean'];gen=c['sleep_first']['gen_reward_pos']['mean']
        ax.bar(i-.15,truth,.3,color='#888888',label='Recorded' if i==0 else None)
        ax.bar(i+.15,gen,.3,color=col,label='Generated' if i==0 else None)
    ax.set_xticks([0,1],['P1-F','Beta-TSP']);ax.set_ylabel('P(net reward > 0.5)')
    ax.set_title('D  Natural first-sleep contexts: premature rewards');ax.legend(fontsize=8)
    fig.suptitle('Loss regression localization: retained information, readout coverage, and generation are distinct',fontsize=14)
    fig.savefig(HERE/'evidence.png',dpi=175);fig.savefig(HERE/'evidence.pdf');plt.close(fig)
    print('saved synthesis.json, evidence.png and evidence.pdf',flush=True)


if __name__=='__main__':main()
