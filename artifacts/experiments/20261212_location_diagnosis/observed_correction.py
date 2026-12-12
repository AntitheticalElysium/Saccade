"""Reuse the older learned two-view verifier on *flagged* missing real observations."""
import json
from importlib import import_module
import numpy as np
import torch
from .crossed import OUT
from .route_audit import panels,OFF,router_with_time
from saccade import model as M,train as T

def track(A,parts,head,prev,prev_v,nxt,next_v,action):
    tab=A.pair_tables(parts);cc=parts['cell'];B=len(prev);cells=tab['cells'];dvec=tab['dvec']
    old=cc(prev[:,cells],prev_v);new=cc(nxt[:,cells],next_v)
    z=cc.evidence(torch.einsum('bce,bde->bcd',new,old))[:,None]
    _,score,ovl=A.align(tab,z,tab['world'][cells].expand(B,1,-1),torch.zeros(B,1,2),torch.ones(B,1,dtype=torch.bool),key='dvec')
    lp,mu,ls=head(prev,prev_v,action)
    prior=A.box_logprob(lp,mu,ls,dvec[None].expand(B,-1,-1),A.WIDTH)
    L=(score[:,0]+prior).masked_fill(ovl[:,0]==0,-torch.inf)
    none=cc.nu+prior.max(-1).values;Z=torch.logsumexp(torch.cat([L,none[:,None]],1),1)
    best=L.argmax(1);used=(L[torch.arange(B),best]-Z).exp()>=A.ADMIT
    mode=head.mode(prev,prev_v,action)[0]
    # Adapt the old verifier's decoded spatial bin to the learned Classic support.
    # This measures its categorical decision, outside the old trail/commit mechanism.
    use_bin=head.protos[torch.cdist(dvec[best],head.protos).argmin(1)]
    return mode,use_bin,used

@torch.no_grad()
def main():
    torch.set_num_threads(2)
    A=import_module('artifacts.experiments.20261124_learned_location.location')
    P=import_module('artifacts.experiments.20261125_place_memory.place')
    parts=A.load(A.RUN/'location_v9.pt');tab=A.pair_tables(parts);cc=parts['cell']
    head=P.load()['motion'];games=torch.load(P.LM.DATA/'tokens_panel.pt',mmap=True,map_location='cpu',weights_only=False)
    cfg=T.load_cfg();w=M.M0(cfg);T.set_location(w,cfg);router=router_with_time()
    with np.load(T.ROOT/cfg['memory']['sensor']/'s0_dev_labels.npz') as z:
        spans=np.r_[0,np.cumsum(z['ep_T']+1)];tiles=z['s_view']
    out=[]
    for game in games:
        xy=game['pos'].numpy().astype(int);pos=xy-xy[0];true=np.diff(pos,axis=0)
        e=game['e'];r=np.random.default_rng(39537+e);missing=r.random(len(true))<.10;ix=np.flatnonzero(missing)
        p=game['p'].float();v=game['v'].float();a=game['prev_action'][1:].long()
        if not len(ix):continue
        options={k:true.copy() for k in ('zero','prior','verified')};options['zero'][ix]=0;accept=0
        for sub in np.array_split(ix,max(1,int(np.ceil(len(ix)/128)))):
            idx=torch.tensor(sub);B=len(idx);cells=tab['cells'];dvec=tab['dvec']
            mode,use_bin,used=track(A,parts,head,p[idx],v[idx],p[idx+1],v[idx+1],a[idx])
            options['prior'][sub]=mode.round().long().numpy()
            options['verified'][sub]=torch.where(used[:,None],use_bin,mode).round().long().numpy()
            accept+=int(used.sum())
        valid=panels.facts(xy,tiles[spans[e]:spans[e+1]].reshape(len(xy),-1))['archive']
        query=np.arange(71,len(pos),16)
        for name,delta in options.items():
            path=np.vstack([np.zeros(2,int),delta.cumsum(0)])
            row=dict(ep=e,mode=name,masked=len(ix),right=int((delta[ix]==true[ix]).all(1).sum()),
                     moved=int(true[ix].any(1).sum()),moved_right=int(((true[ix]!=0).any(1)&(delta[ix]==true[ix]).all(1)).sum()),
                     end_l1=int(abs(path[-1]-pos[-1]).sum()),accepted=accept,eligible=int(valid[query].sum()),routed=0,physical=0)
            if len(query):
                n=len(path);pt=torch.from_numpy(path);ts=torch.from_numpy(query)[None];u=torch.ones_like(ts)
                seen=torch.cat([torch.ones(n,1,dtype=torch.long),torch.arange(n)[:,None],pt],1)[None]
                _,al=router(w.denoiser.place,seen,u,ts,pt[query][None],torch.ones_like(u,dtype=torch.bool))
                if al is not None:
                    t=query[al.time.numpy()];dst=al.dst.numpy();src=al.src.numpy();old=al.first_time[al.group].numpy()
                    good=np.flatnonzero((dst<63)&(src<63));good=good[valid[t[good],dst[good]]]
                    row.update(routed=len(good),physical=int(((xy[t[good]]+OFF[dst[good]])==(xy[old[good]]+OFF[src[good]])).all(1).sum()))
            out.append(row)
    (OUT/'observed_correction.json').write_text(json.dumps(out,indent=1)+'\n')
if __name__=='__main__':main()
