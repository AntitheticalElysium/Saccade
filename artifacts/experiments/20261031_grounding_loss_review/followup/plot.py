"""Standalone diagnostic figure; all panels use measured artifacts."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE=Path(__file__).resolve().parent


def noise(name):
    r=json.loads((HERE/f'{name}_panel.json').read_text())['rows']
    return np.array([t['sensor_variance']['p'] for t in r if t['stratum']=='dark'])


def main():
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(2,2,figsize=(12,7.5),layout='constrained')
    ax=axes[0,0]
    for world,color,label in [('base','#27658d','Original P1'),('p1f','#c16b36','P1-F')]:
        y=[noise(f'{world}{k:02d}_cpu').mean() for k in (1,5,10)]
        ax.plot([10,50,100],y,'o-',color=color,label=label,lw=2)
    ax.set(title='A. Fresh night static retained in peripheral tokens',xlabel='P1 frame budget completed (%)',ylabel='Token variance per scalar (CPU float32)');ax.legend(frameon=False)
    ax=axes[0,1]
    for j,(name,color,label) in enumerate([('base10','#27658d','Original P1'),('p1f10','#c16b36','P1-F')]):
        rr=json.loads((HERE/f'{name}_panel.json').read_text())['rows']
        yy=[np.mean([r['denoise_map']['5.0']['weighted_mse'] for r in rr if r['stratum']==s]) for s in ('bright','dark')]
        ax.bar(np.arange(2)+(j-.5)*.32,yy,width=.3,color=color,label=label)
    ax.set(xticks=[0,1],xticklabels=['Bright: no fresh static','Dark'],title='B. High-noise denoising error (sigma = 5)',ylabel='Weighted map-token MSE');ax.legend(frameon=False)
    ax=axes[1,0];names=['MM','NM','MN','NN','BM','SM'];labels=['Faithful\nboth','NLL TSP\nfaithful rec','Faithful TSP\nNLL rec','NLL\nboth','Beta TSP\nfaithful rec','MSE TSP\nnorm control']
    colors=['#899aa8','#477a98','#a7b4bd','#5d6671','#509175','#8767a1']
    yy=[noise(n).mean() for n in names]
    ax.bar(np.arange(6),yy,color=colors);ax.axhline(noise('p1f05').mean(),color='#c16b36',ls='--',lw=1,label='Shared checkpoint 5 start')
    ax.set(xticks=np.arange(6),xticklabels=labels,title='C. After 256 matched full-model updates',ylabel='Peripheral sensor variance (GPU bf16)');ax.tick_params(axis='x',labelsize=8);ax.legend(frameon=False,fontsize=8)
    ax=axes[1,1]
    y=[]
    for n in names:
        d=json.loads((HERE/f'{n}_movement.json').read_text());ok=np.array(d['valid'],bool)
        y.append(float(np.mean(np.array(d['f_generated'])[ok]-np.array(d['f_real'])[ok])))
    ax.bar(np.arange(6),y,color=colors);ax.axhline(0,color='#555',lw=1)
    ax.set(xticks=np.arange(6),xticklabels=labels,title='D. Did generated movement follow the scene?',ylabel='Generated minus recorded shift functional');ax.tick_params(axis='x',labelsize=8)
    fig.suptitle('Grounding-loss diagnosis: sensor noise is real; prediction must be checked separately',fontsize=14)
    fig.savefig(HERE/'diagnosis.png',dpi=170);fig.savefig(HERE/'diagnosis.pdf')


if __name__=='__main__':main()
