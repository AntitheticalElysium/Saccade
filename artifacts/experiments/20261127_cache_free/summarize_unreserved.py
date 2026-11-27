"""Pair frozen and adapted memory policies by request, bootstrap by episode."""
import json
from pathlib import Path

import numpy as np

OUT=Path(__file__).resolve().parent/'run'
FILES={
    'native':'native', '408/4+4':'budget_long4','408/0+8':'budget_long0',
    '604/0+8':'u604_r0_k8','800/0+8':'u800_r0_k8','800/4+4':'u800_r4_k8',
    '408/0+6':'u408_r0_k6','408/0+4':'u408_r0_k4',
    '800/0+6':'u800_r0_k6','800/0+4':'u800_r0_k4',
    'low_adapt/0+6':'low_adapt_r0_k6','low_adapt/0+4':'low_adapt_r0_k4',
    'low_adapt/0+8':'low_adapt_r0_k8',
    'ctl800/4+4':'ctl800_r4_k8','ctl800/0+8':'ctl800_r0_k8',
    '408/2+4':'u408_r2_k6','408/2+2':'u408_r2_k4','800/2+4':'u800_r2_k6','800/2+2':'u800_r2_k4',
    'ctl800/2+4':'ctl800_r2_k6','ctl800/2+2':'ctl800_r2_k4',
}
rows={name:np.load(OUT/f'{file}.npz') for name,file in FILES.items() if (OUT/f'{file}.npz').exists()}
base=rows['408/4+4']
for name,part in rows.items():
    for key in ('ep','time','count_previous_still','count_previous_moved','count_recent_return','count_new'):
        assert np.array_equal(base[key],part[key]),(name,key)
    if name!='native':
        assert np.array_equal(base['count_archived_return'],part['count_archived_return']),name
episodes,group=np.unique(base['ep'],return_inverse=True)
ids=np.random.default_rng(408800).integers(len(episodes),size=(2000,len(episodes)))
metrics=('full','s0_full','previous_still','previous_moved','archived_return','new','hud','glimpse','lighting')


def ratio(diff,ref):
    d=np.bincount(group,weights=diff)
    b=np.bincount(group,weights=ref)
    draws=100*d[ids].sum(1)/b[ids].sum(1).clip(1e-9)
    return [100*float(d.sum()/b.sum()),*np.quantile(draws,(.025,.975)).tolist()]


def metric(row,key):
    return row['intact/'+key]


def pair(name,ref):
    keys=tuple(k for k in metrics if not (k=='archived_return' and 'native' in (name,ref)))
    return {k:ratio(metric(rows[name],k)-metric(rows[ref],k),metric(rows[ref],k)) for k in keys}


result={'requests':len(group),'episodes':len(episodes),'comparisons':{},'donors':{},'dreams':{},'cost':{}}
comparisons=(('408/0+8','408/4+4'),('604/0+8','408/0+8'),('800/0+8','408/0+8'),
             ('800/0+8','408/4+4'),('800/0+8','native'),('800/0+8','800/4+4'),
             ('408/0+6','408/0+8'),('408/0+4','408/0+8'),
             ('800/0+6','800/0+8'),('800/0+4','800/0+8'),
             ('low_adapt/0+6','800/0+6'),('low_adapt/0+4','800/0+4'),
             ('low_adapt/0+6','800/0+8'),('low_adapt/0+4','800/0+8'),
             ('low_adapt/0+6','low_adapt/0+8'),('low_adapt/0+4','low_adapt/0+8'),
             ('ctl800/4+4','408/4+4'),('ctl800/0+8','ctl800/4+4'),('800/0+8','ctl800/4+4'),('800/4+4','ctl800/4+4'),
             ('408/2+4','408/4+4'),('408/2+2','408/4+4'),('800/2+4','800/4+4'),('800/2+2','800/4+4'),
             ('ctl800/2+4','ctl800/4+4'),('ctl800/2+2','ctl800/4+4'))
for a,b in comparisons:
    if a in rows and b in rows:
        result['comparisons'][f'{a} vs {b}']=pair(a,b)
if '800/4+4' in rows and '800/0+8' in rows:
    f0,f4=(rows[k] for k in ('408/0+8','408/4+4'))
    a0,a4=(rows[k] for k in ('800/0+8','800/4+4'))
    result['penalty_change_408_to_800']={k:ratio((metric(a0,k)-metric(a4,k))-(metric(f0,k)-metric(f4,k)),metric(base,k)) for k in metrics}

for label,row in rows.items():
    if 'ages' not in row:
        continue
    age,valid=row['ages'],row['valid']
    result['donors'][label]={'mean_recent':float(((age<=4)&valid).sum(1).mean()),
                            'latest_present':float(row['has_latest'].mean()),
                            'older_revisit_coverage':float(row['shown_archived_return'].sum()/row['count_archived_return'].sum()),
                            'mean_candidate_age':float(age[valid].mean())}
for a,b in (('408/0+8','800/0+8'),('408/4+4','800/4+4')):
    if a in rows and b in rows:
        assert np.array_equal(rows[a]['ages'],rows[b]['ages']) and np.array_equal(rows[a]['valid'],rows[b]['valid'])

def dream_comparison(ref,arm):
    def counts(path):
        vals=json.loads(path.read_text())['by_episode']
        return {(band,ep):(hits,n) for channel,band,ep,hits,n in vals if channel=='recorded'}
    a,b=counts(ref),counts(arm)
    assert a.keys()==b.keys()
    result={}
    for band in ('le16','17-64','65+'):
        keys=sorted(k for k in a if k[0]==band)
        x,y=(np.array([r[k] for k in keys]) for r in (a,b))
        assert np.array_equal(x[:,1],y[:,1])
        weights=x[:,1]
        d=100*(y[:,0]-x[:,0])
        ix=np.random.default_rng(2301).integers(len(keys),size=(2000,len(keys)))
        result[band]={'draw_cells':int(weights.sum()),'ref_accuracy':float(x[:,0].sum()/weights.sum()),
                      'arm_accuracy':float(y[:,0].sum()/weights.sum()),'delta_pp':float(d.sum()/weights.sum()),
                      'ci95_pp':np.quantile(d[ix].sum(1)/weights[ix].sum(1),(.025,.975)).tolist()}
    return result


ref=OUT/'u408_dream/dream_2000_smoke.json'
for label in ('u800_dream','low_adapt_dream'):
    path=OUT/label/'dream_2000_smoke.json'
    if ref.exists() and path.exists():
        result['dreams'][label]=dream_comparison(ref,path)

for frames in (8,6,4):
    vals={}
    for steps in (64,256):
        path=OUT/f'full_update_{steps}_c_r0_k{frames}.json'
        if not path.exists():
            continue
        data=json.loads(path.read_text())
        vals[str(steps)]=data if 'status' in data else data[str(steps)]['c']['median']
    path=OUT/f'streaming_c_r0_k{frames}.json'
    if path.exists():
        vals['streaming_ms']=json.loads(path.read_text())['median_ms']
    if vals:
        result['cost'][str(frames)]=vals
base_cost=result['cost'].get('8',{})
for budget,vals in result['cost'].items():
    if all('total_s' in r.get(str(steps),{}) for steps in (64,256) for r in (base_cost,vals)):
        vals['schedule_delta_h_vs8']=sum(n*(vals[str(s)]['total_s']-base_cost[str(s)]['total_s']) for s,n in ((64,12500),(256,3125)))/3600
(OUT/'unreserved_summary.json').write_text(json.dumps(result,indent=2)+'\n')
for name,values in result['comparisons'].items():
    print(name,{k:round(v[0],3) for k,v in values.items()})
print('donors',result['donors'])
print('cost',result['cost'])
