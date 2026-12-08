"""Action interventions at a single transition, before open-loop errors accrue."""
import importlib
import json
from pathlib import Path

import numpy as np
import torch

from . import corpus as C
from saccade import chooser as G, data as D, model as M, train as TR

HERE=Path(__file__).resolve().parent
OUT=HERE/"run"
W=importlib.import_module("artifacts.experiments.20261204_ap1p_world_test.dream")
DEV=W.DEV
P=importlib.import_module("artifacts.experiments.20261203_eye_routes.recent")


def panel(cfg):
    eps=D.load_split(cfg)["dev"]
    tape=np.load(C.TAPE/"positions_v2.npz")
    ids={str(k):i for i,k in enumerate(tape["keys"])}
    off=np.r_[0,np.cumsum(tape["lengths"])]
    pos=tape["pos"]
    rng=np.random.default_rng(120795)
    sites=[]
    for j in rng.permutation(len(eps)):
        e=eps[j]
        i=ids[e.key]
        p=pos[off[i]:off[i+1]]
        s=D.episode_fields(e)
        a=s["actions_taken"].numpy()
        game=s["game_state"].numpy()
        t=np.arange(32,min(len(a)-1,384))
        b=C.direction(C.delta(p[t],p[t-1]),6)
        d=C.direction(C.delta(p[t+1],p[t]),6)
        ok=(game[t-1]==0)&(game[t]==0)&(game[t+1]==0)&(b>0)&(d>0)&(a[t]>0)
        turns=np.flatnonzero(ok&(d!=b))
        straight=np.flatnonzero(ok&(d==b))
        if len(turns) and len(straight):
            for choices,is_turn in ((turns,True),(straight,False)):
                q=int(rng.choice(choices))
                k=int(t[q])
                sites.append((j,k,int(is_turn),p[k].copy(),p[k+1].copy()))
        if len(sites)>=96:
            break
    assert len(sites)>=48
    return eps,sites


def prefix(data,obs,ri,pred,den,tc,seed):
    tau=tc/den.k_max
    code=M.shortcut_code(tc,den.k_max.bit_length()-1,den.k_max)
    gen=torch.Generator(device=DEV).manual_seed(seed)
    sel=slice(-9,-1)
    h=tuple(z[:,sel]*tau+torch.randn(z[:,sel].shape,device=DEV,generator=gen)*(1-tau) for z in obs.parts())
    return P.prefix_cache(den,h,torch.full(data["action"][:,sel].shape,code,device=DEV),
                          data["prev_action"][:,sel],(pred[:,sel],ri[:,sel]),obs.fix[:,sel])


@torch.no_grad()
def measure(model,cfg,eps,sites,seed):
    n=len(sites)
    rng=np.random.default_rng(seed)
    length=26
    looks=D.fixation_prior(rng,(n,length))
    tape=D.gather(eps,[[(e,l+1,j,*looks[l,k]) for k,j in enumerate(range(t-24,t+2))]
                        for l,(e,t,*_) in enumerate(sites)])
    c=TR.tensors(tape,DEV)
    with TR.autocast(DEV,cfg):
        obs=model.perception(c["frames"],c["fixation"])
        ri,rs=model.record.scan(model.record.input(obs.p,obs.g,obs.fix),c["first"],model.record.zero(n,DEV))
        emb=model.belief.percept_embed(obs,rs)
        action=c["action"]
        tok=model.belief.tokens(emb,c["reward"],c["terminated"],action)
        y,carry=model.belief(tok[:,:-4],model.belief.initial(n,DEV))
        bp=torch.cat((torch.zeros_like(y[:,:1]),y[:,1::2],y[:,-1:]),1)
        pred=model.belief.memory(bp)
        hist=prefix(c,obs,ri,pred,model.denoiser,cfg["edm"]["shortcut"]["context_signal"],seed+318)
        take=lambda q:q[:,-2:-1]
        target=lambda q:q[:,-1:]
        actual=take(action)
        wrong=(actual+1)%4+1
        keys=(actual,torch.zeros_like(actual),wrong)
        state=[]
        for key in keys:
            xx=model.belief.tokens(take(emb),take(c["reward"]),take(c["terminated"]),key)
            seq,_=model.belief(xx,carry)
            state.append(model.belief.memory(seq[:,1:]))
        den=model.denoiser
        a_code=M.shortcut_code(0,den.k_max.bit_length()-1,den.k_max)
        code=torch.full(actual.shape,a_code,device=DEV)
        gen=torch.Generator(device=DEV).manual_seed(seed+319)
        true=target(obs.p).float()[:,0]
        pos=np.array([[a,b] for _,_,_,a,b in sites])
        cell=np.floor(pos/32).astype(int).clip(0,8)
        loc=torch.as_tensor(cell[:,:,1]*9+cell[:,:,0],device=DEV)
        values=[]
        for r in range(3):
            x=tuple(torch.randn(target(z).shape,device=DEV,generator=gen) for z in obs.parts())
            modes=((keys[0],state[0]),(keys[1],state[1]),(keys[2],state[2]),(keys[1],state[0]),(keys[0],state[1]))
            res=[]
            for key,b in modes:
                pred=den.step(x,code,key,(b,target(ri)),target(obs.fix),hist)[0][0][:,0]
                err=(pred.float()-true).square().mean(-1)
                res.append(torch.stack((err.mean(-1),err.gather(1,loc).mean(-1)),-1))
            values.append(torch.stack(res,1))
    return torch.stack(values).mean(0).cpu().numpy()


def main():
    torch.set_num_threads(2)
    results={}
    all_rows=[]
    for tag in ("ckpt_01","ckpt_05","ckpt_08","ckpt_10"):
        W.CKPT=W.CKPT.parent/f"{tag}.pt"
        model,cfg=W.load()
        eps,site=panel(cfg)
        scores=np.concatenate([measure(model,cfg,eps,site[i:i+6],120801+i) for i in range(0,len(site),6)])
        assert np.isfinite(scores).all()
        label=np.array([x[2] for x in site])
        all_rows.append(scores)
        turns={}
        for kind,mask in (("straight",label==0),("turn",label==1)):
            s=scores[mask]
            r=np.random.default_rng(120818).integers(len(s),size=(4096,len(s)))
            res={}
            for j,name in enumerate(("noop_both","wrong_both","noop_denoiser_only","noop_belief_only"),1):
                d=s[:,j]-s[:,0]
                ci=np.quantile(d[r].mean(1),[.025,.975],axis=0)
                res[name]=dict(mean=d.mean(0).tolist(),interval=ci.T.tolist())
            turns[kind]=dict(n=len(s),factual=s[:,0].mean(0).tolist(),delta=res)
        results[tag]=turns
        print(tag,turns,flush=True)
        (OUT/"checkpoints.json").write_text(json.dumps(results,indent=2)+"\n")
        del model
        torch.cuda.empty_cache()
    np.savez(OUT/"checkpoint_rows.npz",values=np.stack(all_rows),episode=np.array([q[0] for q in site]),turn=label)


if __name__=="__main__":
    main()
