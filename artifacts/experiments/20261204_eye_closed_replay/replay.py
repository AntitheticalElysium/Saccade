"""Causal replay of gaze policies with independent sensory state."""
import argparse
import importlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

ARGS = sys.argv[1:]
sys.argv = sys.argv[:1]
B = importlib.import_module("artifacts.experiments.20261203_predictive_look.bench")
F = importlib.import_module("artifacts.experiments.20261203_predictive_look.fit")
S = importlib.import_module("saccade.eval.s1")
M,E,D,C,TR,DEV = B.M,B.E,B.D,B.C,B.TR,B.DEV
OUT = Path(__file__).resolve().parent/"run"
FIXED = (6,13,24,38,42)
WIDTH = 49
RISK = -.025


def episode_id(ep):
    return ep.shard, ep.slot


def panel(cfg, group):
    if group=="cal":
        all_eps=[e for e in D.load_split(cfg)["train"] if e.T>=256]
        order=np.random.default_rng(120396).permutation(len(all_eps))
        episodes=[all_eps[i] for i in order[120:144]]
        return episodes,np.full(24,32),np.full(24,-1),64

    labels=np.load(S.LABELS/"s0_dev_labels.npz")
    episodes=S.episodes(labels)
    with np.load(B.OUT/"dev.npz") as old:
        excluded=set(map(tuple,old["sources"]))
    rng=np.random.default_rng(120551)
    pool=[episodes[i] for i in rng.permutation(len(episodes))
          if episodes[i].T>=256 and episode_id(episodes[i]) not in excluded]
    natural=pool[:64]
    if group in ("natural","shuffle","tiles","lagged"):
        return natural,rng.integers(16,112,size=64),np.full(64,-1),128
    event,starts,anchors=[],[],[]
    for ep in pool[64:]:
        reward=D.RP.episode_fields(ep.shard,ep.slot)["rewards"][:238].numpy()
        hits=np.flatnonzero(reward<RISK)
        hits=hits[hits>=48]
        if not len(hits):
            continue
        t=int(rng.choice(hits))
        event.append(ep)
        starts.append(min(t-int(rng.integers(16,32)),216))
        anchors.append(t)
        if len(event)==64:
            break
    assert len(event)==64
    assert all(16<=t-s<=31 and s+40<=256 for s,t in zip(starts,anchors))
    return event,np.asarray(starts),np.asarray(anchors),40


def choose_modes(group):
    if group=="cal":
        return [f"fixed_{w}" for w in FIXED]
    if group in ("shuffle","lagged"):
        return [group]
    cal=json.loads((OUT/"cal_selected.json").read_text())
    return ["chooser","joint_a","joint_b","uniform",*[f"fixed_{w}" for w in
            sorted({24,cal["visual"],cal["outcome"]})]]


def heads():
    models={}
    for key,seed in (("joint_a",120501),("joint_b",120502)):
        store=torch.load(B.OUT/f"head_{seed}.pt",map_location=DEV,weights_only=True)
        h=F.Readout(len(store["mean"])).to(DEV).eval()
        h.load_state_dict(store["head"])
        models[key]=(h,store["mean"],store["std"],store["select"]["joint"]["temp"])
    return models


def expand_cache(cache, repeat):
    return dict(t=cache["t"],kv=[tuple(repeat(z) for z in pair) for pair in cache["kv"]])


def scatter_carry(model,tokens,start):
    """Split a common real prefix into each clip's actual starting state."""
    n=len(start)
    carry=model.belief.initial(n,DEV)
    result=model.belief.initial(n,DEV)
    last=0
    for t in sorted(set(start.tolist())):
        _,carry=model.belief(tokens[:,2*last:2*t],carry)
        ix=torch.as_tensor(np.flatnonzero(start==t),device=DEV)
        M.carry_put(result,ix,M.carry_rows(carry,ix))
        last=t
    return result


def log_crop(model,g,v,fix,truth):
    cells=M.window(fix)
    h=model.tsp.reconstruct(g[:,0],v[:,0],cells)
    pixel=model.pixels(h,v[:,0],cells)
    return -M.pixel_nll(*pixel,truth).mean((-1,-2))


def fine_forecast(model,cfg,cache,mem,prev,inputs,fix):
    den=model.denoiser
    p,g,v=inputs
    ladder,e,d=M.shortcut_ladder(cfg)
    k,tc=den.k_max,cfg["edm"]["shortcut"]["context_signal"]
    code=lambda tau,step: torch.full(p.shape[:2],M.shortcut_code(tau,step,k),device=DEV)
    pc=code(tc,k.bit_length()-1)
    clamp=cfg["perception"]["periphery"]["tanh_clamp"]
    kept=[]
    for i,(level,tau) in enumerate(ladder):
        gc=code(level,e)
        if i==0:
            pred=den.step((p,g,v),(pc,gc),prev,mem,fix,cache,kept)[0][1]
        else:
            pred=den.glimpse_step(g,gc,prev,fix,cache,kept)
        g=g+d*(pred.float().clamp(-clamp,clamp)-g)/(1-tau)
    return g


def score_visual(model,cfg,obs,data,next_t,rows,cache,mem,repeat,gen,tiles=False):
    den=model.denoiser
    n=len(rows)
    next_p,next_v=obs.p[rows,next_t,None],obs.v[rows,next_t,None]
    next_a=repeat(data["prev_action"][rows,next_t,None])
    tau=cfg["edm"]["shortcut"]["context_signal"]/den.k_max
    normal=lambda shape:torch.randn(shape,generator=gen,device=DEV)
    visual=[]
    probes=[]
    for _ in range(2):
        if tiles:
            choices=torch.tensor((0,3,6,21,24,27,42,45,48),device=DEV)
            w=choices[torch.randint(len(choices),(n,),generator=gen,device=DEV)]
        else:
            w=torch.randint(WIDTH,(n,),generator=gen,device=DEV)
        focus=C.CENTRES.to(DEV)[w]
        truth=M.cell_pixels(M.crop(data["frames"][rows,next_t],focus))
        pc=tau*next_p+(1-tau)*normal(next_p.shape)
        vc=tau*next_v+(1-tau)*normal(next_v.shape)
        gc=normal(obs.g[rows,next_t,None].shape)
        g=fine_forecast(model,cfg,cache,mem,next_a,tuple(repeat(z) for z in (pc,gc,vc)),
                        repeat(focus)[:,None])
        visual.append(log_crop(model,g,repeat(next_v),repeat(focus),repeat(truth)))
        probes.append(w)
    _,step,_=M.shortcut_ladder(cfg)
    code=torch.full(next_a.shape,M.shortcut_code(0,step,den.k_max),device=DEV)
    inp=(repeat(normal(next_p.shape)),repeat(torch.zeros_like(gc)),repeat(normal(next_v.shape)))
    out=den.step(inp,code,next_a,mem,repeat(focus)[:,None],cache)[0][0]
    mse=(out[:,:,:63].float()-repeat(next_p[:,:,:63]).float()).square().mean((1,2,3))
    return torch.stack(visual,-1),mse,torch.stack(probes,-1)


def policy_prob(modes,states,models,old,at_t,shuffle):
    n=len(old)
    p=[]
    for i,name in enumerate(modes):
        if name=="chooser":
            pi=old
        elif name=="uniform":
            pi=torch.full_like(old,1/WIDTH)
        elif name=="shuffle":
            pi=shuffle[:,at_t]
        elif name.startswith("fixed_"):
            fp=F.fixed(int(name.removeprefix("fixed_")))
            pi=torch.from_numpy(fp).to(DEV,dtype=old.dtype).expand_as(old)
        else:
            m,mean,std,temp=models[name]
            estimate=m((states[:,i].half().float()-mean)/std)
            pi=F.policy(estimate,"joint",temp)
        p.append(pi)
    return torch.stack(p,1).reshape(n*len(modes),WIDTH)


@torch.no_grad()
def run_batch(model,cfg,teacher,models,eps,ids,start,anchors,length,modes,shuffle,smoke,
              playback=None,tiles=False,look_override=None,policy_state=None,score_predictions=True):
    den=model.denoiser
    n,arms=len(ids),len(modes)
    rows=torch.arange(n,device=DEV)
    ts=torch.as_tensor(start,device=DEV)
    end=int((start+length).max())+1
    warm=np.random.default_rng(120561+int(ids[0]))
    tape=C.CENTRES[warm.integers(WIDTH,size=(n,end))].numpy()
    c=D.gather(eps,[[(int(e),i+1,t,*tape[i,t]) for t in range(end)] for i,e in enumerate(ids)])
    data=TR.tensors(c,DEV)
    with TR.autocast(DEV,cfg):
        obs,rin,rst,tokens,past,_=B.observations(model,data)
        carry=scatter_carry(model,tokens,start)
    old=B.chooser_prob(teacher,cfg,obs,c)
    repeat=lambda q:q.repeat_interleave(arms,0)
    gather=lambda q,t:q[rows,t,None]
    carried=M.carry_rows(carry,repeat(rows))
    belief=repeat(gather(past,ts))
    k,tc=den.k_max,cfg["edm"]["shortcut"]["context_signal"]
    code=M.shortcut_code(tc,k.bit_length()-1,k)
    write_code=torch.full((n*arms,1),code,device=DEV)
    source=torch.Generator(device=DEV).manual_seed(120567+int(ids[0]))
    target=torch.Generator(device=DEV).manual_seed(120568+int(ids[0])+(1521 if tiles else 0))
    jitter=lambda x:torch.randn(x.shape,generator=source,device=DEV)*(1-tc/k)
    h=ts[:,None]+torch.arange(-8,0,device=DEV)
    take=lambda x:x[rows[:,None],h]
    base=[take(x) for x in obs.parts()]
    with TR.autocast(DEV,cfg):
        warm_inputs=tuple(x*(tc/k)+jitter(x) for x in base)
        prior=B.RC.prefix_cache(den,warm_inputs,
                                torch.full(h.shape,code,device=DEV),take(data["prev_action"]),
                                (take(past),take(rin)),take(obs.fix))
        if policy_state is not None:
            policy_state.warm(model, tuple(repeat(x[:, -1:]) for x in warm_inputs),
                              write_code, repeat(take(data["prev_action"])[:, -1:]),
                              tuple(repeat(take(z)[:, -1:]) for z in (past,rin)),
                              repeat(take(obs.fix)[:, -1:]), repeat(base[1][:, -1:]))
    cache=expand_cache(prior,repeat)
    outputs={k:[] for k in ("policy","look","reward_nll","negative_risk","visual","coarse","query_windows")}
    raw_rewards=[]
    clamp_path=smoke
    for i in range(length):
        t=ts+i
        p,g,v=(gather(z,t) for z in obs.parts())
        p0=p*(tc/k)+jitter(p)
        v0=v*(tc/k)+jitter(v)
        gn=jitter(g)
        inputs=tuple(repeat(x) for x in (p0,gn,v0))
        mem=belief,repeat(gather(rin,t))
        prev=repeat(gather(data["prev_action"],t))
        fix0=repeat(gather(obs.fix,t))
        u=repeat(torch.rand((n,),generator=source,device=DEV))
        if playback is None:
            decision=[]
            hook=den.final_norm.register_forward_hook(lambda _,a,y:decision.append(y[:,0,:M.N]))
            try:
                with TR.autocast(DEV,cfg):
                    den.step(inputs,write_code,prev,mem,fix0,cache)
                    if clamp_path and i==0:
                        different=tuple(z if j!=1 else z+3 for j,z in enumerate(inputs))
                        den.step(different,write_code,prev,mem,fix0,cache)
                        torch.testing.assert_close(decision[0],decision[1],atol=0,rtol=0)
            finally:
                hook.remove()
            feature=B.read_tokens(decision[0]).reshape(n,arms,WIDTH,-1)
            prob=policy_prob(modes,feature,models,old[rows,t-8],i,shuffle)
            if look_override is not None:
                prob=look_override(prob,model,inputs,write_code,prev,mem,fix0)
            if policy_state is not None:
                with TR.autocast(DEV,cfg):
                    prob=policy_state.pick(prob,model,inputs,write_code,prev,mem,fix0,cache)
                    if hasattr(policy_state,"feedback"):
                        policy_state.feedback(model,cfg,data,obs,rin,rst,t,cache,carried,inputs,mem,i)
            if i==0 and arms>1:
                ref=feature[:,0].unsqueeze(1).expand_as(feature)
                torch.testing.assert_close(feature,ref,atol=0,rtol=0)
            win=(prob.cumsum(-1)<=u[:,None]).sum(-1).clamp_max(WIDTH-1)
        else:
            prob=playback["policy"][:,i].reshape(n*arms,WIDTH)
            win=playback["look"][:,i].long().flatten()
            if tiles:
                torch.testing.assert_close(win,(prob.cumsum(-1)<=u[:,None]).sum(-1).clamp_max(WIDTH-1))
        fix=C.CENTRES.to(DEV)[win]
        with TR.autocast(DEV,cfg):
            pixels=M.crop(repeat(data["frames"][rows,t]),fix)
            fine=E.fovea(model.perception,pixels)
            if policy_state is not None:
                policy_state.write(model, fine[:,None], fix[:,None])
            _,new=den.step((inputs[0],inputs[1]+fine[:,None]*(tc/k),inputs[2]),
                           write_code,prev,mem,fix[:,None],cache)
            cache=den.commit(cache,new)
            percept=M.Percept(repeat(p[:,0]),fine,repeat(v[:,0]),fix)
            emb=model.belief.percept_embed(percept,repeat(gather(rst,t)[:,0]))
            tok=model.belief.tokens(emb[:,None],*(repeat(gather(data[j],t))
                    for j in ("reward","terminated","action")))
            y,carried=model.belief(tok,carried)
            belief=model.belief.memory(y[:,1:2])
            h=model.outcome.features(y[:,1],None)
            reward=gather(data["reward"],t+1)[:,0]
            rn=-model.outcome.reward_logp(h,repeat(reward))
            risk=model.outcome.bin_logp(h)[:,model.outcome.bin_value<RISK].logsumexp(-1).exp()
            scoring=((i%8==0)|(start+i==anchors))&score_predictions
            if np.any(scoring):
                new_mem=belief,repeat(gather(rin,t+1))
                vl,mc,pw=score_visual(model,cfg,obs,data,t+1,rows,cache,new_mem,repeat,target,
                                      tiles=tiles)
                mask=repeat(torch.as_tensor(scoring,device=DEV))
                vl=vl.masked_fill(~mask[:,None],torch.nan)
                mc=mc.masked_fill(~mask,torch.nan)
            else:
                vl=torch.full((n*arms,2),torch.nan,device=DEV)
                mc=torch.full((n*arms,),torch.nan,device=DEV)
                pw=torch.full((n,2),-1,device=DEV)
        vals=(prob,win,rn,risk,vl,mc)
        for name,z in zip(outputs,vals):
            outputs[name].append(z.reshape(n,arms,*z.shape[1:]).float())
        outputs["query_windows"].append(pw)
        raw_rewards.append(reward)
    return {**{name:torch.stack(v,1).cpu().numpy() for name,v in outputs.items()},
            "reward":torch.stack(raw_rewards,1).cpu().numpy()}


def load_shuffle():
    """Derange each illumination stratum without changing its multiset of looks."""
    with np.load(OUT/"natural.npz") as z:
        stage_lights=alignment(z["sources"],z["start"],z["policy"].shape[1],"s_light")
        index=z["names"].tolist().index("joint_a")
        base=z["policy"][:,:,index].copy()
    rng=np.random.default_rng(120575)
    shuffled=base.copy()
    moved=0
    for i,light in enumerate(stage_lights):
        for band in (light<.5,light>=.5):
            tids=np.flatnonzero(band)
            if len(tids)>1:
                order=rng.permutation(tids)
                other=np.roll(order,1)
                shuffled[i,order]=base[i,other]
                moved+=len(tids)
    print("shuffled policy frames",moved,base.shape[:2],flush=True)
    return shuffled


def rotate_trace(z):
    length=z["policy"].shape[1]
    light=alignment(z["sources"],z["start"],length,"s_light")>=.5
    joint=z["names"].tolist().index("joint_a")
    order=np.broadcast_to(np.arange(length),(len(light),length)).copy()
    for i,row in enumerate(light):
        edges=np.flatnonzero(row[1:]!=row[:-1])+1
        cuts=np.r_[0,edges,length]
        for a,b in zip(cuts[:-1],cuts[1:]):
            order[i,a:b]=np.roll(np.arange(a,b),(b-a)//2)
    row=np.arange(len(order))[:,None]
    displaced=order!=np.arange(length)
    assert (light[row,order]==light).all()
    # Exact adjacent source pair held except at phase boundaries and wraps.
    print("rotated frames",int(displaced.sum()),"adjacent source pairs retained",float((np.diff(order)==1).mean()),flush=True)
    return {k:z[k][row,order,joint,None] for k in ("policy","look")}


def alignment(sources,start,length,key):
    lab=np.load(S.LABELS/"s0_dev_labels.npz")
    pairs=list(zip(lab["ep_shard"],lab["ep_slot"]))
    offsets=np.r_[0,np.cumsum(lab["ep_T"]+1)]
    at=np.array([offsets[pairs.index(tuple(ep))]+t for ep,t in zip(sources,start)])
    return lab[key][at[:,None]+np.arange(length)]


def calibrate(z,modes):
    vis=np.nanmean(z["visual"],axis=(0,1,3))
    reward=z["reward_nll"].mean((0,1))
    chosen=dict(visual=int(modes[vis.argmax()].split("_")[1]),
                outcome=int(modes[reward.argmin()].split("_")[1]))
    (OUT/"cal_selected.json").write_text(json.dumps({**chosen,"NLL":reward.tolist(),
             "visual_score":vis.tolist(),"names":modes},indent=2)+"\n")
    print("selected static",chosen,flush=True)


@torch.no_grad()
def run(group,smoke):
    torch.set_num_threads(2)
    model,cfg,teacher=B.load()
    models=heads()
    eps,start,anchors,length=panel(cfg,group)
    names=choose_modes(group)
    if smoke:
        eps,start,anchors,length=eps[:2],start[:2],anchors[:2],10
    shuffle=load_shuffle() if group=="shuffle" else None
    if group in ("tiles","lagged"):
        with np.load(OUT/"natural.npz") as z:
            np.testing.assert_array_equal(z["sources"][:len(eps)],[episode_id(ep) for ep in eps])
            np.testing.assert_array_equal(z["start"][:len(eps)],start)
            if group=="tiles":
                assert z["names"].tolist()==names
                stored={k:z[k][:len(eps),:length] for k in ("policy","look")}
            else:
                stored=rotate_trace(z)
                stored={k:v[:len(eps),:length] for k,v in stored.items()}
    else:
        stored=None
    output=[]
    for a in range(0,len(eps),6):
        ids=np.arange(a,min(len(eps),a+6))
        schedule=torch.from_numpy(shuffle[ids]).to(DEV) if shuffle is not None else None
        playback={k:torch.from_numpy(v[ids]).to(DEV) for k,v in stored.items()} if stored else None
        output.append(run_batch(model,cfg,teacher,models,eps,ids,start[ids],anchors[ids],
                                length,names,schedule,smoke,playback,group=="tiles"))
        print(group,int(ids[-1])+1,len(eps),"peak GiB",torch.cuda.max_memory_allocated()/2**30,flush=True)
    z={k:np.concatenate([b[k] for b in output]) for k in output[0]}
    assert np.isfinite(z["reward_nll"]).all()
    np.testing.assert_allclose(z["policy"].sum(-1),1,atol=1e-6,rtol=0)
    path=OUT/(group+("_smoke" if smoke else "")+".npz")
    np.savez(path,**z,start=start,anchor=anchors,names=names,sources=np.array([episode_id(ep) for ep in eps]))
    if group=="cal" and not smoke:
        calibrate(z,names)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("group",choices=("cal","natural","event","shuffle","tiles","lagged"))
    p.add_argument("--smoke",action="store_true")
    a=p.parse_args(ARGS)
    OUT.mkdir(exist_ok=True)
    run(a.group,a.smoke)
