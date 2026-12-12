from collections import defaultdict
import json
import numpy as np
from .crossed import OUT
from .dream_camera import DELTA

def analyse(rows):
    signals=defaultdict(list)
    for row in rows:signals[(row['ep'],row['kind'],row['draw'])].append(row)
    results={}
    for kind in ('real','supplied','held_pose'):
        subset={k:v for k,v in signals.items() if k[1]==kind}
        for h in (1,8,16,32):
            group=defaultdict(lambda:np.zeros(8,dtype=int));affect=set()
            for (ep,_,draw),v in subset.items():
                z=sorted(v,key=lambda x:x['h'])[:h];truth=np.asarray([r['delta'] for r in z]);target=truth if kind!='held_pose' else np.zeros_like(truth)
                ts,cs=(np.array([r[key] for r in z]) for key in ('token','terrain'))
                td=DELTA[ts.argmin(1)];cd=DELTA[cs.argmin(1)]
                agree=(td==cd).all(1)
                confidence=agree.copy()
                for raw in (ts,cs):
                    p=np.sort(raw,axis=1);confidence&=p[:,0]<.8*p[:,1]
                hit=(td==target).all(1)
                if (confidence&~hit).any():affect.add(ep)
                path_hit=(td.sum(0)==target.sum(0)).all()
                group[ep]+=[confidence.sum(),(confidence&~hit).sum(),len(z),
                            int(confidence.all()),int(confidence.all() and path_hit),
                            int((td.sum(0)==cd.sum(0)).all()),int(path_hit),1]
            a=np.stack(list(group.values()));n=a.sum(0)
            pick=np.random.default_rng(2125).integers(len(a),size=(4000,len(a)));b=a[pick].sum(1);bad=b[:,1]/b[:,0]
            results[f'{kind}_{h}']=dict(high_conf_steps=int(n[0]),different_steps=int(n[1]),all_steps=int(n[2]),difference_ci=np.quantile(bad,[.025,.975]).tolist(),
                per_episode_with_disagreement=len(affect),episodes=len(a),full_path_confident=int(n[3]),full_path_confident_at_supplied_end=int(n[4]),
                readers_agree_end=int(n[5]),token_at_supplied_end=int(n[6]),drawn_paths=int(n[7]))
    return results
if __name__=='__main__':
    (OUT/'camera_stats.json').write_text(json.dumps({f.stem:analyse(json.loads(f.read_text())) for f in OUT.glob('dream_camera_*.json')},indent=2)+'\n')
