"""Scores by paired full maze starts. The pilot remains frozen."""
import json,numpy as np
from pathlib import Path
from nav_scores import metrics,estimate,D

def report():
    base=D/'run'/'guided'
    arms=['uniform','image','task','task+belief','task+intention']
    rows=[];clock=[];changes=[]
    for j in range(3):
        items=[dict(np.load(base/f'{a}_{j}.npz')) for a in arms]
        m=[]
        for case in items:
            assert np.array_equal(case['seeds'],np.arange(8)+38270001+j*8)
            assert np.array_equal(case['goal'][0],items[0]['goal'][0])
            assert np.array_equal(case['fix'][0],items[0]['fix'][0])
            np.testing.assert_allclose(case['xyz'][0],items[0]['xyz'][0],rtol=0,atol=0)
            assert len(case['goal'])==1000
            v=metrics(case)
            v['distance_gaze']=np.linalg.norm(np.diff(np.stack([case['fix']//7,case['fix']%7],-1),axis=0),axis=-1).mean(0)
            v['stationary_eye']=(case['fix'][1:]==case['fix'][:-1]).mean(0)
            m.append(v)
        rows.append(m)
        changes.append(np.array([(k['fix']==items[-1]['fix']).mean(0)for k in items]))
        clock.append([(float(a['startup']),float(a['play']))for a in items])
    out=dict(arms=arms,timing=clock,by_batch=rows)
    for field in rows[0][0]:
        all=np.concatenate([np.array([v[field]for v in m],float)for m in rows],axis=1)
        results=out[field]={}
        for tag,arr in [('value',all),('versus_uniform',all-all[0]),('versus_task',all-all[2]),('vs_belief',all-all[3])]:
            intervals=estimate(arr,np.arange(24))
            results[tag]=dict(zip(arms,intervals))
        print(field,np.round(all.mean(1),4),np.round(results['versus_task'][arms[-1]],4))
    (D/'guided.json').write_text(json.dumps(out,indent=1,allow_nan=False,default=lambda x:x.tolist())+'\n')
if __name__=='__main__':report()
