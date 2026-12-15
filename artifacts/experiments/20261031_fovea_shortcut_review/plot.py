"""Standalone figure of current-fixation effects, with episode-bootstrap intervals."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE=Path(__file__).resolve().parent
d=json.loads((HERE/'summary.json').read_text())
fig,axs=plt.subplots(1,2,figsize=(10,4.5),sharey=True)
for ax,kind in zip(axs,['wood','drink']):
    for wi,(world,color,label) in enumerate([('base','#8a99aa','Original P1'),('p1f','#007c91','P1-F')]):
        y=[];lo=[];hi=[]
        for f in ['rule','cover','map']:
            z=d['groups'][f'{world}/guided/{kind}/all/5/{f}']['verified_plus1']
            y.append(100*z['mean']);lo.append(100*(z['mean']-z['ci95'][0]));hi.append(100*(z['ci95'][1]-z['mean']))
        x=np.arange(3)+(wi-.5)*.34
        ax.bar(x,y,width=.32,label=label,color=color,yerr=[lo,hi],capsize=3)
        for xx,yy,hh in zip(x,y,hi):ax.text(xx,yy+hh+3,f'{yy:.1f}%',ha='center',fontsize=9)
    ax.axhline(100,color='#666666',ls='--',lw=1)
    ax.set_title(kind.capitalize()+' +1',fontweight='bold')
    ax.set_xticks(np.arange(3),['Rule crop','Other crop\ncontains counter','Map crop'])
    ax.set_ylim(0,112);ax.spines[['top','right']].set_visible(False)
    ax.grid(axis='y',alpha=.12);ax.set_axisbelow(True)
axs[0].set_ylabel('Verified gain in generated periphery (%)')
axs[0].legend(loc='upper right',frameon=False)
fig.suptitle('The same history and DO action; only the next fixation changes',fontsize=13,fontweight='bold')
fig.text(.5,.015,'Simulator: +1 in all 96 histories per counter. Four futures each. Unreadable samples count as unverified;\n'
        'intervals bootstrap episodes. Both real counter-covering crops decode correctly in P1-F.',ha='center',fontsize=9)
fig.tight_layout(rect=(0,.10,1,.94))
fig.savefig(HERE/'fixation_effect.png',dpi=180)
fig.savefig(HERE/'fixation_effect.pdf')
