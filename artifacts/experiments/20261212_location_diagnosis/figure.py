"""Plot physical donor correctness and the crossed causal intervention on held-out data."""
from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from .crossed import HERE,OUT
def main():
    r=json.loads((OUT/'route.json').read_text())['summary']['replicate']
    g=json.loads((OUT/'paired.json').read_text())['raw']
    colors=['#17445c','#17445c','#c97740','#a34937']
    fig,axes=plt.subplots(1,2,figsize=(10.5,3.8),width_ratios=(1,1.08),constrained_layout=True)
    ax=axes[0];keys=['clean','translated','one_missed','drop0.100_draw0'];y=np.arange(len(keys));pct=np.array([100*r[k]['physical']/r[k]['routed'] for k in keys])
    ax.barh(y,pct,color=colors,height=.55)
    for i,k in enumerate(keys):
        ax.text(min(pct[i]+1.7,102),i,f"{r[k]['physical']}/{r[k]['routed']}",va='center',fontsize=9)
    ax.set_yticks(y,['Clean trajectory','Global translation','One missed move','10% silent dropout']);ax.invert_yaxis();ax.set_xlim(0,126);ax.set_xticks([0,25,50,75,100]);ax.set_xlabel('Correct physical cell among routed targets (%)')
    ax.set_title('Where the router actually looked',loc='left',fontweight='bold');ax.spines[['top','right','left']].set_visible(False)
    ax=axes[1];data=np.zeros((2,2,2))
    for seed_index,s in enumerate((73034,94673)):
        for route in range(2):
            for storage in range(2):data[route,storage,seed_index]=g[f'verified-mub_min-mub_min-{s}-{route}-{storage}']['mse']/g[f'verified-mub_min-mub_min-{s}-0-0']['mse']
    image=ax.imshow(data.mean(-1),vmin=1,vmax=3.5,cmap='YlOrRd',aspect='auto')
    for i in range(2):
        for j in range(2):
            ax.text(j,i,f'{data[i,j,0]:.2f}× / {data[i,j,1]:.2f}×',ha='center',va='center',color='white' if data[i,j].mean()>2.4 else '#232323',fontweight='bold',fontsize=11)
    ax.set_xticks([0,1],['Clean write address','Drifting write address'])
    ax.set_yticks([0,1],['Clean donor\nselection','Drifting donor\nselection']);ax.tick_params(length=0,pad=7)
    ax.set_title('Compact bank prediction error',loc='left',fontweight='bold')
    ax.set_xlabel('Pixel MSE relative to clean, seed 1 / seed 2')
    for sp in ax.spines.values():sp.set_visible(False)
    fig.savefig(HERE/'location_diagnosis.png',dpi=170,bbox_inches='tight');plt.close(fig)
if __name__=='__main__':main()
