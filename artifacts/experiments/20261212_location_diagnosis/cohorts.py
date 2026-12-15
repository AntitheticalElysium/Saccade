"""Summarize the corpus, trajectory and physical-donor tests with episode resampling."""
import json
import numpy as np
from .crossed import OUT

def ratio(rows, numerator, denominator):
    groups=sorted(set(r['e'] for r in rows));data=np.zeros((len(groups),2))
    gi={e:i for i,e in enumerate(groups)}
    for r in rows:data[gi[r['e']]] += [r[numerator],r[denominator]]
    idx=np.random.default_rng(69321).integers(len(groups),size=(4000,len(groups)))
    x,y=data.T;s=x[idx].sum(1);v=y[idx].sum(1);return dict(hits=int(x.sum()),denominator=int(y.sum()),fraction=x.sum()/y.sum(),ci=np.quantile(s[v>0]/v[v>0],[.025,.975]).tolist())
def main():
    motion=json.loads((OUT/'motion.json').read_text());routes=json.loads((OUT/'route.json').read_text())
    result={'corpus':routes['corpus'],'motion':{},'geometry':{},'mitigation':{}}
    for kind in ('windows','branches'):
        for h in sorted({r['h'] for r in motion[kind]}):
            for name,mode in [('mode',True),('sample',False)]:
                r=[x for x in motion[kind] if x['h']==h and (x['draw']==-1)==mode]
                result['motion'][f'{kind}_{name}_{h}']=ratio(r,*(['hit','total'] if kind=='windows' else ['right','served']))
    for panel,rr in routes['summary'].items():
        for prefix in ('clean','translated','one_missed','query_only_plus_one','drop0.002','drop0.010','drop0.020','drop0.100'):
            r=[dict(x,e=x['episode']) for x in routes['rows'] if x['panel']==panel and x['config'].startswith(prefix)]
            result['geometry'][panel+'_'+prefix]=dict(physical=ratio(r,'physical','routed'),coverage=ratio(r,'routed','eligible'),same_terrain=ratio(r,'same_terrain','routed'),
                    disagree_events=sum(x.get('agree_but_wrong',0)+x.get('different_but_right',0) for x in r))
    for filename in ('observed_correction','silent_check','repair_poses'):
        f=OUT/(filename+'.json')
        if not f.exists():continue
        rows=json.loads(f.read_text());groups={}
        for mode in set(x['mode'] for x in rows):
            group=[x for x in rows if x['mode']==mode]
            groups[mode]={k:sum(x[k] for x in group) for k in group[0] if k not in ('ep','mode')}
        result['mitigation'][filename]=groups
    (OUT/'cohorts.json').write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':main()
