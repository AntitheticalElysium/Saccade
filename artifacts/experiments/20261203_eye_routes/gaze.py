"""Matched native candidate gains and an offline look-head benchmark."""
import argparse
import importlib
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F

ARGS=sys.argv[1:]
sys.argv=sys.argv[:1]
R=importlib.import_module("artifacts.experiments.20261203_eye_routes.recent")
N=importlib.import_module("artifacts.experiments.20261203_mamba_credit.run_native")
E, M, D, TR, CH, DEV, A = R.E,R.M,R.D,R.TR,R.CH,R.DEV,R.A
OUT=Path(__file__).resolve().parent/"run"
SCORES=("belief_change","visual_gain","reward_gain")


def make_panel(cfg, group, smoke, compact):
    if group=="dev":
        _,es,_,_,_=E.readout_panel(cfg,False)
    else:
        all_= [e for e in D.load_split(cfg)["train"] if e.T>=256]
        order=np.random.default_rng(120396).permutation(len(all_))[:120]
        choose=order[:96] if group=="train" else order[96:]
        es=[all_[i] for i in choose]
    if compact and group=="train":
        es=es[:64]
    if smoke: es=es[:2]
    rng=np.random.default_rng({"train":120397,"val":120398,"dev":120399}[group])
    frames = []
    for e,p in enumerate(es):
        f=D.RP.episode_fields(p.shard,p.slot)
        rew=f["rewards"][:255].numpy()
        # Same sampling support in either branch. Regular sites are the natural
        # panel; action outcomes alone enrich the additional diagnostic sites.
        grid=np.arange(16,255,8 if group=="dev" and not compact else 16)
        neg=np.flatnonzero(rew<-.025)
        neg=np.setdiff1d(neg[neg>=16],grid)
        extra=rng.choice(neg,min(5,len(neg)),replace=False)
        rows=np.r_[grid,extra]
        if smoke: rows=rows[:2]
        frames.extend((e,int(t),bool(t in grid),bool(rew[t]<-.025)) for t in sorted(rows))
    return es,np.asarray(frames),CH.CENTRES[rng.integers(49,size=(len(es),256))].numpy()


@torch.no_grad()
def visual_values(model, states, p, v, truth):
    # Use the same next-frame map, shared by every candidate window.
    result=[]
    N=len(states)
    for group in torch.arange(N,device=DEV).split(128):
        b=states[group]
        c=torch.arange(63,device=DEV).expand(len(b),-1)
        h=model.tsp.predict(b,p[group],v[group],c)
        m,ls=model.pixels(h,v[group],c)
        result.append(M.pixel_nll(m,ls,truth[group]).mean((-1,-2)))
    return torch.cat(result)


@torch.no_grad()
def candidates(model, cfg, data, obs, rst, carry, at, t):
    batch=len(at)
    fix=CH.CENTRES.to(DEV).repeat(batch,1)
    rr=at.repeat_interleave(49)
    pix=M.crop(data["frames"][rr,t],fix)
    both=torch.cat([pix,E.blurred_crop(pix,model.perception.acuity)])
    gp=E.fovea(model.perception,both)
    p=M.Percept(obs.p[rr,t].repeat(2,1,1),gp,obs.v[rr,t].repeat(2,1),fix.repeat(2,1))
    emb=model.belief.percept_embed(p,rst[rr,t].repeat(2,1,1))
    a=model.belief.tokens(emb[:,None],*(data[k][rr,t,None].repeat(2,1) for k in ("reward","terminated","action")))
    y,_=model.belief(a,E.doubled(M.carry_rows(carry,rr)))
    b= y[:,0].float()
    distance=(b[:len(rr)]-b[len(rr):]).norm(dim=-1)
    forecast=model.outcome.features(y[:,1],None)
    r=model.outcome.reward_logp(forecast,data["reward"][rr,t+1].repeat(2))
    gain=r[:len(rr)]-r[len(rr):]
    # Whole raster as 81 canonical cell pixel vectors; score the 63 map cells.
    full=data["frames"][at,t+1].reshape(batch,9,7,9,7,3).transpose(2,3).reshape(batch,81,147)[:,:63]
    truth=full.repeat_interleave(49,0).repeat(2,1,1)
    nll=visual_values(model,y[:,1],obs.p[rr,t+1].repeat(2,1,1),obs.v[rr,t+1].repeat(2,1),truth)
    return torch.stack((distance,nll[len(rr):]-nll[:len(rr)],gain),-1).reshape(batch,49,3).float().cpu().numpy()


@torch.no_grad()
def build(group,smoke=False,compact=False):
    model,cfg,_=E.load("start")
    es,rows,windows=make_panel(cfg,group,smoke,compact)
    den=model.denoiser
    feats=np.empty((len(rows),den.W),np.float32)
    values=np.empty((len(rows),49,len(SCORES)),np.float32)
    taps=[]
    handle=den.look.head.register_forward_pre_hook(lambda _,args:taps.append(args[0].float().cpu()))
    for a in range(0,len(es),4):
        ids=np.arange(a,min(a+4,len(es)))
        sub=np.flatnonzero(np.isin(rows[:,0],ids))
        end=int(rows[sub,1].max())+2
        raw=D.gather(es,[[(int(i),int(i)+1,t,*windows[i,t]) for t in range(end)] for i in ids])
        c=TR.tensors(raw,DEV)
        gen=torch.Generator(device=DEV).manual_seed(120390+a)
        with TR.autocast(DEV,cfg):
            obs=model.perception(c["frames"],c["fixation"])
            rin,rst=model.record.scan(obs.p,c["first"],model.record.zero(len(ids),DEV))
            tokens=model.belief.tokens(model.belief.percept_embed(obs,rst),c["reward"],c["terminated"],c["action"])
            y,_=model.belief(tokens,model.belief.initial(len(ids),DEV))
            bp=torch.cat([torch.zeros_like(y[:,:1]),y[:,1::2][:,:-1]],1)
            belief=model.belief.memory(bp)
            old=0
            carry=model.belief.initial(len(ids),DEV)
            k,tc=den.k_max,cfg["edm"]["shortcut"]["context_signal"]
            def noise(z):return (1-tc/k)*torch.randn(z.shape,device=DEV,generator=gen)+(tc/k)*z
            code=M.shortcut_code(tc,k.bit_length()-1,k)
            for t in sorted(set(rows[sub,1])):
                _,carry=model.belief(tokens[:,old*2:t*2],carry)
                old=t
                ix=sub[rows[sub,1]==t]
                at=torch.as_tensor(rows[ix,0]-a,device=DEV)
                n=len(at)
                take=tuple(noise(z[at,t-8:t]) for z in obs.parts())
                cache=R.prefix_cache(den,take,torch.full((n,8),code,device=DEV),c["prev_action"][at,t-8:t],
                                     (belief[at,t-8:t],rin[at,t-8:t]), obs.fix[at,t-8:t])
                taps.clear()
                dummy=obs.fix[at,t:t+1]
                inputs=(noise(obs.p[at,t:t+1]),torch.zeros_like(obs.g[at,t:t+1]),noise(obs.v[at,t:t+1]))
                E.grouped_step(den,inputs,torch.full((n,1),code,device=DEV),c["prev_action"][at,t:t+1],
                               (belief[at,t:t+1],rin[at,t:t+1]),dummy,cache,np.full(n,den.window),look_t=8)
                assert len(taps)==1 and taps[0].shape==(n,den.W)
                feats[ix]=taps[0].numpy()
                values[ix]=candidates(model,cfg,c,obs,rst,carry,at,t)
        if smoke or a%16==0 or a+len(ids)==len(es):
            print(group,"episodes",a+len(ids),"of",len(es),"peak GiB",torch.cuda.max_memory_allocated()/2**30,flush=True)
    handle.remove()
    assert np.isfinite(values).all() and np.isfinite(feats).all()
    name=f"{group}{'_smoke' if smoke else ''}"
    np.savez(OUT/f"{name}.npz", features=feats, value=values, rows=rows,
             sources=[(e.shard,e.slot) for e in es])


def fit(train,val,test,output):
    train_x=torch.from_numpy(train["features"]).to(DEV)
    x_mean,x_std=train_x.mean(0),train_x.std(0).clamp_min(.02)
    features=[(torch.from_numpy(z["features"]).to(DEV)-x_mean)/x_std for z in (train,val,test)]
    out={}
    for i,name in enumerate(SCORES):
        raw=train["value"][:,:,i]
        centered=raw-raw.mean(1,keepdims=True)
        # Fit an expected score per window. Per-scene offsets do not affect choices.
        scale=max(float(np.quantile(abs(centered),.95)),1e-7)
        bounded=np.clip(centered/scale,-5,5)
        targets=torch.from_numpy(bounded-bounded.mean(1,keepdims=True)).to(DEV)
        torch.manual_seed(120402)
        head=E.Look(train_x.shape[1]).head.to(DEV)
        opt=torch.optim.AdamW(head.parameters(),lr=3e-4, weight_decay=.02)
        rng=torch.Generator(device=DEV).manual_seed(120403)
        for _ in range(480):
            pick=torch.randint(len(targets),(96,),generator=rng,device=DEV)
            opt.zero_grad(set_to_none=True)
            y=head(features[0][pick])
            F.mse_loss(y-y.mean(1,keepdim=True), targets[pick]).backward()
            opt.step()
        with torch.no_grad():
            val_logits=head(features[1])
            test_logits=head(features[2])
            val_scores=val["value"][:,:,i]
            is_natural=val["rows"][:,2].astype(bool)
            best=int(val_scores[is_natural].mean(0).argmax())
            temps=(.1,.3,1.,3.)
            val_score=lambda t:(E.executed(val_logits/t).cpu().numpy()*val_scores)[is_natural].sum(1).mean()
            chosen=max(temps,key=val_score)
            pi=E.executed(test_logits/chosen).cpu().numpy()
        fixed=np.full(49,.2/49)
        fixed[best]+=.8
        out[name]={}
        for cat,m in (("natural",test["rows"][:,2]==1),("negative",test["rows"][:,3]==1)):
            eps=test["rows"][m,0]
            panel=A.Panel(eps)
            value=test["value"][m]
            p=pi[m]
            delta=(value*(p-fixed)[:,:,None]).sum(1)
            against_uniform=(value*(p-1/49)[:,:,None]).sum(1)
            # Correctly condition the same average eye: retain the marginal
            # distribution over windows, remove its relation to the current frame.
            against_marginal=(value*(p-p.mean(0))[:,:,None]).sum(1)
            out[name][cat]=dict(n=int(m.sum()),best_fixed=int(best),temp=chosen,
               learned_gain=(value*p[:,:,None]).sum(1).mean(0).tolist(),
               fixed_gain=(value*fixed[None,:,None]).sum(1).mean(0).tolist(),
               uniform_gain=value.mean((0,1)).tolist(),
               learned_minus_fixed={f:panel.mean(delta[:,j],np.ones(len(eps),bool)) for j,f in enumerate(SCORES)},
               learned_minus_uniform={f:panel.mean(against_uniform[:,j],np.ones(len(eps),bool)) for j,f in enumerate(SCORES)},
               learned_minus_marginal={f:panel.mean(against_marginal[:,j],np.ones(len(eps),bool)) for j,f in enumerate(SCORES)},
               argmax_unique=int(len(np.unique(p.argmax(1)))),
               argmax_largest_share=float(np.bincount(p.argmax(1),minlength=49).max()/len(p)))
        print(name,json.dumps(out[name]),flush=True)
    (OUT/f"{output}.json").write_text(json.dumps(out,indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("phase",choices=("train","val","dev","fit"))
    p.add_argument("--smoke",action="store_true")
    p.add_argument("--compact",action="store_true")
    p.add_argument("--output",default="gaze")
    args=p.parse_args(ARGS)
    torch.set_num_threads(2)
    if args.phase=="fit":
        banks=[dict(np.load(OUT/f"{g}.npz")) for g in ("train","val","dev")]
        assert all(not (set(map(tuple,x["sources"])) & set(map(tuple,y["sources"])))
                   for i,x in enumerate(banks) for y in banks[i+1:])
        fit(*banks,args.output)
    else:
        build(args.phase,args.smoke,args.compact)
