"""Standalone research figure from completed measurements."""
from common import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def run():
    z=json.loads((OUT/'fan_scores.json').read_text());rows=z['summary'];names=NAMES
    colors={'D_parent_ref':'#6b7280','pi_s1':'#2563eb','pi_s2':'#8b5cf6'}
    labels={'D_parent_ref':'D','pi_s1':'PI seed 1','pi_s2':'PI seed 2'}
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,ax=plt.subplots(1,3,figsize=(15,4.3));depth=np.array(HORIZONS)
    true=[rows[names[0]]['mob']['real'][str(h)]['any_zombie_adjacent']['simulator_probability']['mean']*100 for h in depth]
    ax[0].plot(depth,true,'o-',c='#111827',label='Simulator, 32 keys')
    for n in names:
        vals=[rows[n]['mob']['real'][str(h)]['any_zombie_adjacent']['predicted_probability']['mean']*100 for h in depth]
        ax[0].plot(depth,vals,'o-',c=colors[n],label=labels[n])
    ax[0].set(title='Danger diverges during imagination',xlabel='Horizon',ylabel='Zombie adjacent at least once (%)',xticks=depth,ylim=(0,30));ax[0].legend(frameon=False,fontsize=9)
    cs=['health','food','drink','energy','wood','stone'];xx=np.arange(len(cs));width=.24
    for i,n in enumerate(names):
        vals=[z['paired_comparisons'][n+'_minus_copy_root'][c+'_ES_H16']for c in cs]
        yy=np.array([v['mean']for v in vals])*9;lo=np.array([v['low']for v in vals])*9;hi=np.array([v['high']for v in vals])*9
        ax[1].bar(xx+(i-1)*width,yy,width,color=colors[n],yerr=[yy-lo,hi-yy],error_kw={'lw':.8,'capsize':2})
    ax[1].axhline(0,c='#111827',lw=.8);ax[1].set_xticks(xx,cs,rotation=32,ha='right')
    ax[1].set(title='H16 consequences: mixed progress',ylabel='Proper score minus root-copy\n(native units; lower is better)')
    ks=['zombie','cow','skeleton'];xx=np.arange(3);width=.19
    for i,n in enumerate(['simulator',*names]):
        vals=[rows[names[0]if n=='simulator'else n]['mob']['real']['16']['arrivals'][c]['simulator'if n=='simulator'else'predicted']['mean']*100 for c in ks]
        ax[2].bar(xx+(i-1.5)*width,vals,width,color='#111827'if n=='simulator'else colors[n])
    ax[2].set_xticks(xx,['Zombie\n151 roots','Cow\n114 roots','Skeleton\n175 roots'])
    ax[2].set(title='New visible mobs are missed',ylabel='Present at H16 when absent at root (%)',ylim=(0,36))
    fig.suptitle('Plain PI retains spatial content but underpredicts consequential change',fontweight='bold',y=1.01)
    fig.text(.01,-.015,'200 DEV episodes; fixed factual action plans; D M1, PI M8, simulator K32. Mob panels use frozen real-fit reader; bank-reader sensitivity agrees on deficits.\nCounter error bars: paired 95% episode bootstrap. Forks freeze after termination. Exploratory evaluation; no model or reader fitting.',fontsize=9)
    fig.tight_layout();fig.savefig(OUT/'dynamics_summary.png',dpi=180,bbox_inches='tight');fig.savefig(OUT/'dynamics_summary.pdf',bbox_inches='tight')
    write(OUT/'figure_provenance.json',dict(source_sha256=pins([Path(__file__),OUT/'fan_scores.json']),outputs=pins([OUT/'dynamics_summary.png',OUT/'dynamics_summary.pdf'])))
    print('figure complete')
if __name__=='__main__':run()
