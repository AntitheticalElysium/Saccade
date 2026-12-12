"""Test if unconditionally trusting the older visual verifier would spoil a clean sensor."""
from importlib import import_module
import json
import numpy as np
import torch
from saccade import model as M,train as T
from .crossed import OUT,router_with_time
from .route_audit import panels,OFF
from .observed_correction import track

@torch.no_grad()
def main():
    torch.set_num_threads(2);A=import_module('artifacts.experiments.20261124_learned_location.location')
    P=import_module('artifacts.experiments.20261125_place_memory.place');parts=A.load(A.RUN/'location_v9.pt');head=P.load()['motion']
    games=torch.load(P.LM.DATA/'tokens_panel.pt',mmap=True,map_location='cpu',weights_only=False)
    cfg=T.load_cfg();w=M.M0(cfg);T.set_location(w,cfg);trace=router_with_time()
    with np.load(T.ROOT/cfg['memory']['sensor']/'s0_dev_labels.npz') as z:
        spans=np.r_[0,np.cumsum(z['ep_T']+1)];tiles=z['s_view']
    rows=[]
    for game in games:
        e=game['e'];xy=game['pos'].numpy();pos=xy-xy[0];truth=np.diff(pos,axis=0);N=len(pos);p=game['p'].float();v=game['v'].float();a=game['prev_action'][1:].long()
        missing=np.random.default_rng(39537+e).random(len(truth))<.10
        matches=[];accept=[]
        for t in range(0,len(truth),128):
            end=min(t+128,len(truth));_,m,u=track(A,parts,head,p[t:end],v[t:end],p[t+1:end+1],v[t+1:end+1],a[t:end])
            matches.append(m.numpy());accept.append(u.numpy())
        visual=np.concatenate(matches).astype(int);accepted=np.concatenate(accept)
        archive=panels.facts(xy,tiles[spans[e]:spans[e+1]].reshape(N,-1))['archive'];q=np.arange(71,N,16)
        for mode in ('perfect_sensor','clean','silent_zero'):
            raw=truth.copy()
            if mode=='silent_zero':raw[missing]=0
            post=raw.copy() if mode=='perfect_sensor' else np.where(accepted[:,None],visual,raw)
            # No visual observation of frame t in the prediction at t.
            path=np.vstack([np.zeros(2,int),post.cumsum(0)-post+raw])
            sensor_right=(raw==truth).all(1);new_right=(post==truth).all(1)
            correct=(~sensor_right)&new_right;spoiled=sensor_right&~new_right
            row=dict(mode=mode,ep=e,n=len(truth),accepted=int(accepted.sum()),raw_misses=int((~sensor_right).sum()),
                  new_misses=int((~new_right).sum()),corrected=int(correct.sum()),spoiled=int(spoiled.sum()),
                  forecast_pose_correct=int((path==pos).all(1).sum()),frames=N,eligible=int(archive[q].sum()),routed=0,right=0)
            if len(q):
                pt=torch.tensor(path);ts=torch.tensor(q)[None];u=torch.ones_like(ts)
                seen=torch.cat([torch.ones(N,1,dtype=torch.long),torch.arange(N)[:,None],pt],1)[None]
                _,al=trace(w.denoiser.place,seen,u,ts,pt[q][None],torch.ones_like(u,dtype=torch.bool))
                if al is not None:
                    dst=al.dst.numpy();src=al.src.numpy();t=q[al.time.numpy()];old=al.first_time[al.group].numpy()
                    ids=np.flatnonzero((dst<63)&(src<63));ids=ids[archive[t[ids],dst[ids]]]
                    row['routed']=len(ids);row['right']=int(((xy[t[ids]]+OFF[dst[ids]])==(xy[old[ids]]+OFF[src[ids]])).all(1).sum())
            rows.append(row)
    (OUT/'silent_check.json').write_text(json.dumps(rows,indent=1)+'\n')
if __name__=='__main__':main()
