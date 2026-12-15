"""Load-dependent error in fixed learned geometry and the byte-matched comparison."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

p=Path(__file__).parent/'run'
r=json.load(open(p/'paired.json'));s=json.load(open(p/'nested_load.json'))
fig,ax=plt.subplots(1,2,figsize=(10.2,4.1),layout="constrained")
colors={64:'#b65e37',128:'#287969',256:'#264666'}
for width in (64,128,256):
    loads=[32,64,96,128,192,256]
    values=[100*np.median([x['rel_error'] for x in s if x['width']==width and x['load']==load]) for load in loads]
    ax[0].plot(loads,values,'o-',lw=2,color=colors[width],label=f"{width} key dimensions")
ax[0].set(xlabel='Distinct addresses written',ylabel='Relative payload reconstruction error (%)',title='Same 16 query addresses at every load')
ax[0].legend(frameon=False,fontsize=8)
labels=['Ordinary\n48 episodes','High load\n12 episodes','Replication\n12 new episodes']
x=np.arange(3); v=np.array([r[g]['arms']['stable-packed']['archived']['vs_native'] for g in ('ordinary','stress','confirmation')])
ax[1].errorbar(x,v[:,0],yerr=np.stack([v[:,0]-v[:,1],v[:,2]-v[:,0]]),fmt='o',ms=8,capsize=5,color='#287969')
ax[1].axhline(0,color='#53636a',lw=1,ls='--')
ax[1].set(xlim=(-.45,2.45),xticks=x,xticklabels=labels,ylabel='Archived-cell error change vs native ridge (%)',title='Fixed-byte table with learned alignment')
for i,b in enumerate(v[:,0]):
    ax[1].annotate(f'{b:+.2f}%',(i,b),xytext=(8,2),textcoords='offset points',fontsize=9)
for a in ax:
    a.spines[['top','right']].set_visible(False);a.grid(axis='y',alpha=.18)
fig.savefig(p/'load_and_quality.png',dpi=160)
