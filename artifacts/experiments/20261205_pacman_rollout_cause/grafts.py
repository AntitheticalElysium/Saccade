"""Matched grafts of specific carried state inputs after the emitted frame."""
import importlib
import json
from pathlib import Path

import numpy as np
import torch

from saccade import data as D, model as M, train as TR

R=importlib.import_module("artifacts.experiments.20261204_ap1p_world_test.diagnose")
if R.W.WORLD != "20261204_ap1_pacman_v2":
    raise RuntimeError("Use WORLD=20261204_ap1_pacman_v2 for this matched causal panel")
OUT=Path(__file__).resolve().parent/"run"
DEV=R.DEV
STEPS=10
ARMS=("native","real_outcome","mean_outcome","real_coarse","real_fine","real_observation",
      "real_everything","real_cache","real_belief_record","noisier_cache","eight_steps","single_bad_view")


def panel(cfg):
    eps=D.load_split(cfg)["dev"]
    prior=np.load(OUT.parents[1]/"20261205_pacman_dynamics_audit/run/horizon_rows.npz")["sources"]
    exclude=set(prior[:,0].tolist())
    raw=np.load(R.OUT/"rollouts.npz")["starts_open"]
    dv=np.load(R.OUT/"tokens_dev.npz")
    offset,pos=dv["offsets"],dv["pos"]
    rng=np.random.default_rng(121551)
    picked=[]
    used=set(exclude)
    for i in rng.permutation(len(raw)):
        e,s=map(int,raw[i])
        if e in used or not np.isfinite(pos[offset[e]+s:offset[e]+s+STEPS]).all():
            continue
        picked.append((e,s))
        used.add(e)
        if len(picked)==40:
            break
    assert len(picked)>=32
    return eps,picked,[pos[offset[e]+s:offset[e]+s+STEPS].copy() for e,s in picked]


def mean_embedding(model,embed,h,act):
    # The outcome map is affine in symlog reward and termination. Take
    # their posterior expectations in that input space.
    out=model.outcome
    pr=out.bin_logp(h).exp()
    ys=M.SYMLOG(out.bin_value.float())
    cond=torch.cat((h[:,None].expand(-1,len(ys),-1),
                    ys[None,:,None].expand(len(h),-1,-1).to(h.dtype)),-1)
    failure=1-out.cont(cond).float().sigmoid().squeeze(-1)
    value=torch.stack(((pr*ys).sum(-1),(pr*failure).sum(-1)),-1).to(embed.dtype)
    b=model.belief
    obs=embed+b.outcome_in(value[:,None])
    return torch.stack((obs,b.action(act).to(obs.dtype)),2).flatten(1,2)


@torch.no_grad()
def inverse_tanh(z,s):
    return s*torch.atanh((z.float()/s).clamp(-1+1e-5,1-1e-5))


def project(z,s):
    return M.out_map(inverse_tanh(z,s),s)


def context_estimate(den,x,pa,memory,fix,cache,cfg,gen,noisy_write=False):
    """The native temporal write with its coarse input or clean estimate."""
    signal=cfg["edm"]["shortcut"]["context_signal"]
    scale=signal/den.k_max
    xs=tuple((1-scale)*torch.randn(t.shape,device=t.device,generator=gen)+scale*t for t in x)
    code=torch.full_like(pa,M.shortcut_code(signal,den.k_max.bit_length()-1,den.k_max))
    estimate,new=den.step(xs,code,pa,memory,fix,cache)
    if noisy_write:
        return den.commit(cache,new),xs[0]
    clamp=cfg["perception"]["periphery"]["tanh_clamp"]
    return den.commit(cache,new),estimate[0].float().clamp(-clamp,clamp)


def do_roll(model,cfg,warm,real,data,fix,arm,seed,reader,position=None,stats=None,record_probe=None):
    n=len(warm)
    gen=torch.Generator(device=DEV).manual_seed(seed)
    if arm=="medoid":
        aux=torch.Generator(device=DEV).manual_seed(seed+4421)
    cache,carry,bp,record,dims=R.stack([R.move(w[:5],DEV) for w in warm])
    grounded=record
    other_record=record
    pa=torch.as_tensor([w[5] for w in warm],device=DEV)[:,None]
    first=torch.zeros(n,1,dtype=torch.bool,device=DEV)
    if arm=="eight_steps":
        sc={**cfg,"edm":{**cfg["edm"],"sampler":{**cfg["edm"]["sampler"],"steps":8}}}
    else:
        sc=cfg
    if arm=="noisier_cache":
        lc={**cfg,"edm":{**cfg["edm"],"shortcut":{**cfg["edm"]["shortcut"],"context_signal":5}}}
    else:
        lc=cfg
    res=[]
    reward_errors=[]
    context_write=arm in ("context_estimate","context_noisy")
    shared_context=arm in ("latest_context","persistent_context")
    previous_coarse=None
    with TR.autocast(DEV,cfg):
        for i in range(STEPS):
            sl=lambda z:z[:,i:i+1]
            look=sl(fix)
            world_record=other_record if arm in ("record_into_world","lag_latest") or context_write else record
            if record_probe is not None:
                world_record=record_probe.read(record)
            memory=model.belief.memory(bp),world_record[:,None]
            z=M.sample(model.denoiser,dims,pa,memory,look,cache,sc,gen)
            if arm=="medoid":
                ranked=[z,*[M.sample(model.denoiser,dims,pa,memory,look,cache,sc,aux) for _ in range(2)]]
                coarse=torch.stack([o[0].flatten(1).float() for o in ranked],1)
                centre=coarse.mean(1,keepdim=True)
                take=(coarse-centre).square().mean(-1).argmin(1)
                b=torch.arange(n,device=DEV)
                z=tuple(torch.stack(q,1)[b,take] for q in zip(*ranked))
            truth=tuple(sl(z) for z in real.parts())
            if arm in ("real_observation","real_everything","real_cache") or (arm=="single_bad_view" and i>0):
                ctx=truth
            elif arm=="real_coarse":
                ctx=truth[0],z[1],truth[2]
            elif arm=="real_fine":
                ctx=z[0],truth[1],z[2]
            else:
                ctx=z
            if context_write:
                cache,estimate=context_estimate(model.denoiser,ctx,pa,memory,look,cache,lc,gen,
                                                noisy_write=arm=="context_noisy")
            else:
                noisy=[] if shared_context else None
                cache=M.context_pass(model.denoiser,ctx,pa,memory,look,cache,lc,gen,noisy_coarse=noisy)
            belief_payload=truth if arm=="real_belief_record" else (z if arm=="real_cache" else ctx)
            rec_payload=belief_payload
            if arm=="record_only":
                rec_payload=truth[0],z[1],z[2]
            elif arm=="belief_only":
                belief_payload=truth[0],z[1],truth[2]
            elif arm=="real_lighting":
                belief_payload=z[0],z[1],truth[2]
            elif arm=="project_coarse":
                pp=project(z[0],model.perception.s)
                rec_payload=belief_payload=pp,z[1],z[2]
            elif arm=="decay_record":
                rec_payload=torch.zeros_like(z[0]),z[1],z[2]
            elif arm=="weak_record":
                rec_payload=.25*z[0],z[1],z[2]
            elif arm in ("player_local","outside_player"):
                xy=reader.read(z[0][:,0].float())[0]
                known=position[:,i]
                relevant=torch.stack((known,xy.nan_to_num(-32)),1)
                index=(relevant/32).floor().long()
                valid=((index>=0)&(index<9)).all(-1)
                loc=(9*index[...,1]+index[...,0]).clamp(0,80)
                selection=(torch.arange(M.N,device=DEV)[None,None,:]==loc[...,None])&valid[...,None]
                selection=selection.any(1)[:,None,:,None]
                if arm=="outside_player":
                    selection=~selection
                coarse=torch.where(selection,truth[0],z[0])
                rec_payload=belief_payload=coarse,z[1],z[2]
            _,updated=model.record.scan(model.record.input(rec_payload[0],rec_payload[1],look),first,record)
            if record_probe is not None:
                record_probe.write(model.record,z[0],noisy[0] if shared_context else truth[0],first)
            if arm=="frozen_record":
                updated=grounded[:,None]
            other=None
            if arm in ("record_into_world","record_into_belief") or context_write:
                coarse=estimate if context_write else truth[0]
                _,other=model.record.scan(model.record.input(coarse,z[1],look),first,other_record)
                other_record=other[:,0]
            elif arm=="lag_latest":
                coarse=z[0] if previous_coarse is None else previous_coarse
                _,other=model.record.scan(model.record.input(coarse,z[1],look),first,record)
                other_record=other[:,0]
                previous_coarse=z[0]
            embed=model.belief.percept_embed(M.Percept(*belief_payload,look),
                                             other if arm=="record_into_belief" else updated)
            h=model.outcome.features(bp[:,0],embed[:,0]).float()
            rt=model.outcome.sample_reward(h,gen)
            done=torch.rand(n,device=DEV,generator=gen)>model.outcome.cont_logit(h,rt).float().sigmoid()
            reward_errors.append(torch.stack(((rt-sl(data["reward"])[:,0]).abs(),
                                               (done!=sl(data["terminated"])[:,0]).float()),-1))
            act=sl(data["action"])
            if arm=="mean_outcome":
                seq=mean_embedding(model,embed,h,act)
            else:
                if arm in ("real_outcome","real_everything","single_bad_view"):
                    rt,done=sl(data["reward"])[:,0],sl(data["terminated"])[:,0]
                seq=model.belief.tokens(embed,rt[:,None],done[:,None],act)
            b,carry=model.belief(seq,carry)
            bp,record,pa=b[:,1:2],updated[:,0],act
            pred=reader.read(z[0][:,0].float())[0]
            res.append(pred)
            if stats is not None:
                p0,p1=inverse_tanh(z[0],model.perception.s),inverse_tanh(truth[0],model.perception.s)
                stats.append(dict(generated_mean_abs=float(p0.mean(-1).abs().mean()),
                                  real_mean_abs=float(p1.mean(-1).abs().mean()),
                                  generated_std=float(p0.std(-1,unbiased=False).mean()),
                                  real_std=float(p1.std(-1,unbiased=False).mean()),
                                  mse=float((z[0].float()-truth[0].float()).square().mean())))
                if context_write:
                    stats[-1]["write_mse"]=float((estimate-truth[0].float()).square().mean())
    return torch.stack(res,1).cpu().numpy(),torch.stack(reward_errors,1).cpu().numpy()


@torch.no_grad()
def main():
    torch.set_num_threads(2)
    model,cfg=R.load()
    ref=R.Tracker().to(DEV).eval()
    ref.load_state_dict(torch.load(R.OUT/"readers.pt",map_location=DEV,weights_only=True)["tracker"])
    eps,sites,positions=panel(cfg)
    all_errors={name:[] for name in ARMS}
    all_outcomes={name:[] for name in ARMS}
    for j in range(0,len(sites),6):
        local=sites[j:j+6]
        warm=[]
        rng=np.random.default_rng(121552+j)
        fix=D.fixation_prior(rng,(len(local),STEPS))
        for e,s in local:
            _,w=R.game_pass(model,cfg,eps,e,rng,[s])
            warm.append((*w[s],int(D.episode_fields(eps[e])["actions_taken"][s-1])))
        tape=D.gather(eps,[[(e,q+1,s+i,*fix[q,i]) for i in range(STEPS)] for q,(e,s) in enumerate(local)])
        data=TR.tensors(tape,DEV)
        with TR.autocast(DEV,cfg):
            obs=model.perception(data["frames"],data["fixation"])
        for a in ARMS:
            yy,oe=do_roll(model,cfg,warm,obs,data,data["fixation"],a,121553+j,ref)
            all_errors[a].append(R.gap(yy,np.asarray(positions[j:j+len(local)])))
            all_outcomes[a].append(oe)
        print(j+len(local),len(sites),flush=True)
    vals={k:np.concatenate(v) for k,v in all_errors.items()}
    out={}
    idx=np.random.default_rng(121560).integers(len(sites),size=(4096,len(sites)))
    for a,err in vals.items():
        hits=err<=8
        diff=hits.astype(float)-(vals["native"]<=8)
        out[a]=dict(n=len(err),within8=hits.mean(0).tolist(),median=np.nanmedian(err,axis=0).tolist(),
                    vs_native=diff.mean(0).tolist(),interval=np.quantile(diff[idx].mean(1),[.025,.975],axis=0).T.tolist(),
                    outcome_error=np.concatenate(all_outcomes[a]).mean((0,1)).tolist())
    (OUT/"grafts.json").write_text(json.dumps(out,indent=2)+"\n")
    np.savez(OUT/"grafts_rows.npz",**vals,sites=np.asarray(sites))
    print({a:[o["within8"][i] for i in (0,4,9)] for a,o in out.items()},flush=True)


if __name__=="__main__":
    main()
