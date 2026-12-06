"""Reread the dream-updated spatial record using only real-history supervision."""
import copy
import json

import numpy as np
import torch
from saccade import model as M

from .grafts import D,DEV,OUT,R,STEPS,TR,do_roll,panel

N_TRAIN=48
H=10


def training_panel(cfg):
    episodes=D.load_split(cfg)["train"]
    rng=np.random.default_rng(121680)
    sites=[]
    for e in rng.permutation(len(episodes)):
        ep=episodes[e]
        state=D.episode_fields(ep)["game_state"].numpy()
        starts=np.arange(48,min(200,len(state)-H))
        ok=[s for s in starts if (state[s:s+H]==0).all()]
        if ok:
            sites.append((e,int(rng.choice(ok))))
        if len(sites)==N_TRAIN:
            break
    assert len(sites)==N_TRAIN
    return episodes,sites


def physical(model,cfg,obs,pa,memory,fix,cache,gen):
    """Native coarse sampler, stopped before its foveal decoder."""
    den=model.denoiser
    ladder,e,d=M.shortcut_ladder(cfg)
    p=torch.randn(obs.p.shape,device=DEV,generator=gen)
    v=torch.randn(obs.v.shape,device=DEV,generator=gen)
    g=torch.zeros_like(obs.g)
    clamp=cfg["perception"]["periphery"]["tanh_clamp"]
    for s,tau in ladder:
        code=torch.full_like(pa,M.shortcut_code(s,e,den.k_max))
        out=den.step((p,g,v),code,pa,memory,fix,cache)[0]
        p=p+(out[0].float().clamp(-clamp,clamp)-p)/(1-tau)*d
        v=v+(out[2].float().clamp(-clamp,clamp)-v)/(1-tau)*d
    return p


@torch.no_grad()
def collect(model,cfg):
    episodes,sites=training_panel(cfg)
    records=[]
    for j in range(0,len(sites),6):
        batch=sites[j:j+6]
        n=len(batch)
        rng=np.random.default_rng(121681+j)
        fix=D.fixation_prior(rng,(n,H))
        warms=[]
        for e,s in batch:
            _,w=R.game_pass(model,cfg,episodes,e,rng,[s])
            warms.append(w[s])
        cache,carry,bp,factual,_=R.stack([R.move(w,DEV) for w in warms])
        corrupt=factual
        first=torch.zeros(n,1,dtype=torch.bool,device=DEV)
        gen=torch.Generator(device=DEV).manual_seed(121682+j)
        chunk=D.gather(episodes,[[(e,q+1,s+t,*fix[q,t]) for t in range(H)] for q,(e,s) in enumerate(batch)])
        data=TR.tensors(chunk,DEV)
        with TR.autocast(DEV,cfg):
            obs=model.perception(data["frames"],data["fixation"])
            for t in range(H):
                sl=lambda z:z[:,t:t+1]
                look=sl(data["fixation"])
                xs=tuple(sl(z) for z in obs.parts())
                this=M.Percept(*xs,look)
                pa=sl(data["prev_action"])
                mem=model.belief.memory(bp),factual[:,None]
                p=physical(model,cfg,this,pa,mem,look,cache,gen)
                cache=M.context_pass(model.denoiser,xs,pa,mem,look,cache,cfg,gen)
                _,truth=model.record.scan(model.record.input(xs[0],xs[1],look),first,factual)
                _,wrong=model.record.scan(model.record.input(p,xs[1],look),first,corrupt)
                factual,corrupt=truth[:,0],wrong[:,0]
                emb=model.belief.percept_embed(this,truth)
                tokens=model.belief.tokens(emb,*(sl(data[k]) for k in ("reward","terminated","action")))
                y,carry=model.belief(tokens,carry)
                bp=y[:,1:2]
                if t>=2:
                    records.append((factual.half().cpu(),corrupt.half().cpu()))
        print("training prefixes",j+n,len(sites),flush=True)
    return tuple(torch.cat(x).flatten(0,1) for x in zip(*records))


def fit(source,real,noisy,clean_only):
    original=copy.deepcopy(source).to(DEV).eval().requires_grad_(False)
    student=copy.deepcopy(source).to(DEV).train().requires_grad_(True)
    opt=torch.optim.AdamW(student.parameters(),lr=1e-4,weight_decay=0)
    rng=torch.Generator().manual_seed(121684)
    holdout=torch.randperm(len(real),generator=rng)[:1024]
    keep=torch.ones(len(real),dtype=torch.bool)
    keep[holdout]=False
    ids=keep.nonzero().flatten()
    for _ in range(280):
        q=ids[torch.randint(len(ids),(512,),generator=rng)]
        good,bad=real[q].to(DEV).float(),noisy[q].to(DEV).float()
        with torch.no_grad():
            mapped=original(good)
        positive=student(good)
        negative=student(good if clean_only else bad)
        loss=((positive-mapped).square().mean()+(negative-mapped).square().mean())/2
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(),1.0,error_if_nonfinite=True)
        opt.step()
    with torch.no_grad():
        r0,r1=real[holdout].to(DEV).float(),noisy[holdout].to(DEV).float()
        goal=original(r0)
        metrics=dict(clean_drift=float((student(r0)-goal).square().mean()),
                     old_corrupt=float((original(r1)-goal).square().mean()),
                     new_corrupt=float((student(r1)-goal).square().mean()))
    return student.eval().requires_grad_(False),metrics


def heldout(cfg):
    ep,previous,_=panel(cfg)
    old=np.load(OUT.parents[1]/"20261205_pacman_dynamics_audit/run/horizon_rows.npz")["sources"]
    blocked={e for e,_ in previous}|set(old[:,0].tolist())
    rng=np.random.default_rng(121689)
    dv=np.load(R.OUT/"tokens_dev.npz")
    off=dv["offsets"]
    pos=dv["pos"]
    chosen,xy=[],[]
    for e in rng.permutation(len(ep)):
        e=int(e)
        if e in blocked:
            continue
        item=D.episode_fields(ep[e])
        st=item["game_state"].numpy()
        cand=[s for s in range(96,min(len(st)-H,380),10) if (st[s:s+H]==0).all()
              and np.isfinite(pos[off[e]+s:off[e]+s+H]).all()]
        if cand:
            s=int(rng.choice(cand))
            chosen.append((e,s))
            xy.append(pos[off[e]+s:off[e]+s+H].copy())
        if len(chosen)==64:
            break
    assert len(chosen)>=48
    return ep,chosen,np.asarray(xy)


@torch.no_grad()
def compare(model,cfg,variants,filename='record_fit_rows.npz'):
    ep,sites,targets=heldout(cfg)
    tracker=R.Tracker().to(DEV).eval()
    tracker.load_state_dict(torch.load(R.OUT/"readers.pt",map_location=DEV,weights_only=True)["tracker"])
    real=[]
    results={k:[] for k in variants}
    for j in range(0,len(sites),6):
        rng=np.random.default_rng(121690+j)
        local=sites[j:j+6]
        n=len(local)
        looks=D.fixation_prior(rng,(n,H))
        warm=[]
        # All three readers see precisely the same factual starting context.
        model.denoiser.record_read=variants["native"]
        for e,s in local:
            _,w=R.game_pass(model,cfg,ep,e,rng,[s])
            warm.append((*w[s],int(D.episode_fields(ep[e])["actions_taken"][s-1])))
        tape=D.gather(ep,[[(e,q+1,s+t,*looks[q,t]) for t in range(H)] for q,(e,s) in enumerate(local)])
        data=TR.tensors(tape,DEV)
        with TR.autocast(DEV,cfg):
            obs=model.perception(data["frames"],data["fixation"])
            real.append(R.gap(tracker.read(obs.p.reshape(n*H,81,16).float())[0].reshape(n,H,2).cpu().numpy(),
                              targets[j:j+n]))
        for name,reader in variants.items():
            model.denoiser.record_read=reader
            pred,_=do_roll(model,cfg,warm,obs,data,data["fixation"],"native",121691+j,tracker)
            results[name].append(R.gap(pred,targets[j:j+n]))
        print("held-out",j+n,len(sites),flush=True)
    arrays={name:np.concatenate(v) for name,v in results.items()}
    idx=np.random.default_rng(121692).integers(len(sites),size=(4096,len(sites)))
    out={}
    for name,x in arrays.items():
        h=x<=8
        delta=h.astype(float)-(arrays["native"]<=8)
        out[name]=dict(hits=h.mean(0).tolist(),median=np.nanmedian(x,0).tolist(),delta=delta.mean(0).tolist(),
                       ci=np.quantile(delta[idx].mean(1),[.025,.975],axis=0).T.tolist())
    np.savez(OUT/filename,**arrays,sites=np.asarray(sites))
    return out


def main():
    torch.set_num_threads(2)
    model,cfg=R.load()
    original=model.denoiser.record_read
    native,noisy=collect(model,cfg)
    clean,clean_metrics=fit(original,native,noisy,True)
    corrected,metrics=fit(original,native,noisy,False)
    print("paired feature fit",clean_metrics,metrics,flush=True)
    report=compare(model,cfg,{"native":original,"clean_control":clean,"robust_record":corrected})
    (OUT/"record_fit.json").write_text(json.dumps(dict(clean=clean_metrics,robust=metrics,report=report),indent=2)+"\n")
    torch.save(corrected.state_dict(),OUT/"robust_record_reader.pt")
    print({k:[r["hits"][j] for j in (0,4,9)] for k,r in report.items()},flush=True)


if __name__=="__main__":
    main()
