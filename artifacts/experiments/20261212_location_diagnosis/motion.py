"""Feed the saved Classic motion head its own held-out real visual inputs. No fitted parameters."""
import json
from importlib import import_module
import numpy as np
import torch
from .crossed import OUT,tag as phase_tag
from .route_audit import panels,OFF,router_with_time
from saccade import train as T,model as M

@torch.no_grad()
def main():
    torch.set_num_threads(2)
    old=import_module('artifacts.experiments.20261125_place_memory.place')
    motion=old.load()['motion']; games=torch.load(old.LM.DATA/'tokens_panel.pt',map_location='cpu',mmap=True,weights_only=False)
    cfg=T.load_cfg();world=M.M0(cfg);T.set_location(world,cfg);mem=world.denoiser.place
    route=router_with_time()
    with np.load(T.ROOT/cfg['memory']['sensor']/'s0_dev_labels.npz') as z:
        spans=np.r_[0,np.cumsum(z['ep_T']+1)];terrain=z['s_view']
    results=[];branches=[];quant=[]
    for game in games:
        e=game['e'];xy=game['pos'].long().numpy();pos=xy-xy[0]
        p=game['p'][:-1].float();v=game['v'][:-1].float();a=game['prev_action'][1:].long()
        logits,mu,ls=motion(p,v,a)
        mode=motion.mode(p,v,a)[0].numpy()
        samples=[motion.sample(p,v,a,torch.Generator().manual_seed(95131+197*e+i)).numpy() for i in range(4)]
        valid=panels.facts(xy,terrain[spans[e]:spans[e+1]].reshape(len(xy),-1))['archive']
        ix=np.flatnonzero(valid.any(1)&(np.arange(len(xy))>=72))
        if len(ix):ix=np.random.default_rng(78011+e).choice(ix,min(2,len(ix)),replace=False)
        for draw,s in enumerate([mode,*samples],-1):
            raw=np.concatenate([np.zeros((1,2)),np.cumsum(s,axis=0)],axis=0)
            estimate=np.rint(s).astype(int);q=np.vstack([np.zeros(2,int),np.cumsum(estimate,axis=0)])
            err=q-pos
            for h in (1,4,8,16,32,64):
                diff=err[h:]-err[:-h]
                moving=np.any(np.diff(pos,axis=0),axis=1) if h==1 else np.zeros(len(diff),bool)
                results.append(dict(e=e,draw=draw,h=h,total=len(diff),hit=int((diff==0).all(1).sum()),moved=int(moving.sum()),
                                    missed_moves=int(((diff!=0).any(1)&moving).sum()),false_moves=int(((diff!=0).any(1)&~moving).sum()) if h==1 else 0))
            if draw==0:
                tag=lambda t:t.astype('f')
                tags=phase_tag(mem.location,torch.as_tensor(tag(raw))).numpy()
                realtags=phase_tag(mem.location,torch.as_tensor(pos)).numpy()
                quant.append(dict(e=e,length=len(pos),eligible_raw_tags=len(np.unique(tags[:-mem.window-1],axis=0)),eligible_true_tags=len(np.unique(realtags[:-mem.window-1],axis=0)),real_unique=len(np.unique(pos,axis=0)),sampled_unique=len(np.unique(tag(raw),axis=0)),
                                  centroid_unique=len(np.unique(q,axis=0)),online_trunc_wrong=int((raw.astype(int)!=q).any(1).sum()),
                                  numerical_error_max=float(np.abs(raw-q).max())))
            # Start every short branch in the correct place with a clean real prefix.
            for h in (1,8,16,32):
                for t in ix:
                    anchor=t-h;path=pos[:t+1].copy();path[anchor:]=pos[anchor]+q[anchor:t+1]-q[anchor]
                    path=torch.from_numpy(path);ts=torch.tensor([[int(t)]]);u=torch.ones_like(ts)
                    seen=torch.cat((torch.ones(t+1,1,dtype=torch.long),torch.arange(t+1)[:,None],path),1)[None]
                    _,al=route(mem,seen,u,ts,path[-1:][None],torch.ones_like(u,dtype=torch.bool))
                    good=stored=right=0
                    if al is not None:
                        dst=al.dst.numpy();src=al.src.numpy();k=(dst<63)&(src<63);ids=np.flatnonzero(k);ids=ids[valid[t,dst[ids]]]
                        oldt=al.first_time[al.group].numpy()[ids];dst=dst[ids];src=src[ids]
                        physical=((xy[t]+OFF[dst])==(xy[oldt]+OFF[src])).all(1)
                        stored=len(src);right=int(physical.sum())
                    branches.append(dict(e=e,t=int(t),draw=draw,h=h,eligible=int(valid[t].sum()),served=stored,right=right,at_true=bool((path[-1].numpy()==pos[t]).all())))
        if e%30==0:print(e,flush=True)
    (OUT/'motion.json').write_text(json.dumps(dict(windows=results,branches=branches,precision=quant),separators=(',',':')))
if __name__=='__main__':main()
