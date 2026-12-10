"""Frozen, paired 80%-learned versus uniform gaze on the archived Pac-Man panels."""
import argparse
from contextlib import nullcontext
from dataclasses import fields
import importlib
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch

from saccade import chooser as C, data as D, model as M, train as T
from artifacts.pacman_display.world import load_world

from .optim import E, HERE, physical, prefill

DIAG=importlib.import_module("artifacts.experiments.20261204_ap1p_world_test.diagnose")
FIT=importlib.import_module("artifacts.experiments.20261206_pacman_eye_cpu.fit_and_read")
SCORE=importlib.import_module("artifacts.experiments.20261205_pacman_v3_data.score")
CLOSED=importlib.import_module("artifacts.experiments.20261206_pacman_eye_cpu.closed")
ARCHIVE=E.ROOT/"20261204_ap1_pacman_v2/run/diagnose"
PANEL=E.SEALED


@torch.inference_mode()
def factual_tokens(model, eps, split, episodes=None):
    """Reuse native reader labels; compute factual periphery using the evaluated world."""
    rng=np.random.default_rng(22516 if split=="train" else 22517)
    out=[]
    with np.load(ARCHIVE/f"tokens_{split}.npz") as old:
        offsets=old["offsets"]
        eps=eps[:len(offsets)-1]
        np.testing.assert_array_equal(D.frame_offsets(eps),offsets)
        pos,scared=old["pos"],old["scared"]
        for i,ep in enumerate(eps[:episodes]):
            x=range(ep.T+1)
            region=slice(offsets[i],offsets[i+1])
            events=np.flatnonzero(scared[region])
            ids=np.unique(np.r_[rng.choice(x,min(160,len(x)),replace=False),
                                rng.choice(events,min(32,len(events)),replace=False)])
            frames=torch.from_numpy(np.stack([D.frames_of(ep,int(j),int(j))[0] for j in ids]))
            p=torch.cat([model.perception.periphery(z)[0] for z in frames.split(32)])
            out.append((p,torch.from_numpy(pos[offsets[i]+ids]),torch.from_numpy(scared[offsets[i]+ids])))
    return tuple(torch.cat(x) for x in zip(*out))


def readers(model, cfg, path, digest, smoke=False):
    tracker=DIAG.Tracker().eval()
    scared=torch.nn.Sequential(torch.nn.Linear(81*16,256),torch.nn.GELU(),torch.nn.Linear(256,1)).eval()
    if path.exists():
        state=torch.load(path,map_location="cpu",weights_only=True)
        assert state["world_sha256"]==digest
        tracker.load_state_dict(state["tracker"])
        scared.load_state_dict(state["scared"])
        print("factual reader checks",state["metrics"],flush=True)
        return tracker,scared
    splits=D.load_split(cfg)
    x,pos,y=factual_tokens(model,splits["train"],"train",8 if smoke else None)
    # Start with the same reader family; all fitting data comes from TRAIN.
    DIAG.DEV=torch.device("cpu")
    tracker=DIAG.fit_tracker(x,pos,80 if smoke else 1800)
    scared=DIAG.fit_scared(x,y,80 if smoke else 1400)
    u,p,z=factual_tokens(model,splits["dev"],"dev",8 if smoke else None)
    with torch.inference_mode():
        xy=tracker.read(u)[0].numpy()
        actual=p.numpy()
        where=np.isfinite(actual[:,0])
        visible=np.isfinite(xy[:,0])
        err=DIAG.gap(xy,actual)
        forecast=scared(u.flatten(1))[:,0].numpy()>0
    metrics={"train_frames":len(x),"factual_frames":len(u),"present_recall":float(visible[where].mean()),
             "factual_within_4px":float((err[where]<=4).mean()),
             "median_px_on_found":float(np.median(err[where & visible])),
             "fright_recall":float(forecast[z.numpy()].mean()),
             "fright_false_rate":float(forecast[~z.numpy()].mean())}
    if not smoke:
        torch.save({"world_sha256":digest,"tracker":tracker.state_dict(),"scared":scared.state_dict(),"metrics":metrics},path)
    print("factual reader checks",metrics,flush=True)
    return tracker,scared


@torch.inference_mode()
def warm_game(model,cfg,eps,i,starts):
    """Traverse the complete real prefix once per game; share it across that game's roots."""
    seed=22518+331*int(i)
    den=model.denoiser
    k=den.k_max
    signal=cfg["edm"]["shortcut"]["context_signal"]
    width=den.window*sum(block.temporal for block in den.blocks)
    looks=D.fixation_prior(np.random.default_rng(seed),(max(starts),))
    gen=torch.Generator().manual_seed(seed)
    initial=model.record.zero(1)
    raw=noisy=initial
    carry=model.belief.initial(1)
    forecast=torch.zeros(1,1,cfg["belief"]["width"])
    snapshots={}
    retained=None
    length=max(starts)
    pts=sorted({0,*starts,*range(64,length,64)})
    for a,b in zip(pts[:-1],pts[1:]):
        d=T.tensors(D.gather(eps,[[(i,1,t,*looks[t]) for t in range(a,b)]]),torch.device("cpu"))
        obs=model.perception(d["frames"],d["fixation"])
        n=M.context_noise(obs.parts(),signal/k,gen)
        raw_history,raw_seq=model.record.scan(model.record.input(*obs.parts()[:2],obs.fix),d["first"],raw)
        if cfg["record"].get("noisy_denoiser"):
            history,noisy_seq=model.record.scan(model.record.input(*n[:2],obs.fix),d["first"],noisy)
        else:
            history,noisy_seq=raw_history,raw_seq
        emb=model.belief.percept_embed(obs,raw_seq)
        tok=model.belief.tokens(emb,d["reward"],d["terminated"],d["action"])
        y,carry=model.belief(tok,carry)
        prior=torch.cat((forecast,y[:,1::2][:,:-1]),1)
        forecast=y[:,-1:]
        raw,noisy=raw_seq[:,-1],noisy_seq[:,-1]
        new=(*n,d["prev_action"],obs.fix,history,model.belief.memory(prior))
        retained=tuple((x if retained is None else torch.cat((retained[j],x),1))[:,-width:].clone()
                       for j,x in enumerate(new))
        if b in starts:
            p,g,v,prev,fix,record,belief=retained
            code=torch.full_like(prev,M.shortcut_code(signal,k.bit_length()-1,k))
            # Temporal RoPE depends on relative position. All cache tails use the same origin.
            cache=prefill(den,(p,g,v),code,prev,(belief,record),fix)
            snapshots[b]=(cache,carry,forecast,raw,noisy,tuple(x.shape[2:] for x in (p,g,v)))
    return snapshots


def stack_snaps(snapshots):
    assert len({x[0]["t"] for x in snapshots})==1
    cat=lambda z:torch.cat(list(z))
    kvs=[x[0]["kv"] for x in snapshots]
    cache=dict(t=snapshots[0][0]["t"],kv=[tuple(cat(z) for z in zip(*rows)) for rows in zip(*kvs)])
    mix=[x[1] for x in snapshots]
    carry=tuple(type(parts[0])(*(cat(getattr(p,f.name) for p in parts) for f in fields(parts[0])))
                for parts in zip(*mix))
    return cache,carry,*(cat(z) for z in zip(*(x[2:5] for x in snapshots))),snapshots[0][-1]


@torch.inference_mode()
def factual_rollin(model,cfg,eps,roots,snapshots,head,seed,span):
    cache,carry,belief,raw,noisy,shapes=stack_snaps(snapshots)
    den=model.denoiser
    k=den.k_max
    tc=cfg['edm']['shortcut']['context_signal']
    gen=torch.Generator().manual_seed(seed)
    eye=torch.Generator().manual_seed(seed+1)
    rows=[[(ep,ep+1,t,1,1) for t in range(end-span,end)] for ep,end in roots]
    d=T.tensors(D.gather(eps,rows),torch.device('cpu'))
    p_all,v_all=model.perception.periphery(d['frames'])
    for t in range(span):
        sl=slice(t,t+1)
        signal=tc/k
        p,v=p_all[:,sl],v_all[:,sl]
        p_noisy,v_noisy=M.context_noise((p,v),signal,gen)
        pre=d['prev_action'][:,sl]
        mem=model.belief.memory(belief),noisy[:,None]
        u=torch.rand(len(roots),generator=eye)
        if head is None:
            pick=(u*49).long()
        else:
            code=torch.full_like(pre,M.shortcut_code(tc,k.bit_length()-1,k))
            features=E.features(den,p_noisy,v_noisy,mem[1],code,pre,mem[0])
            pick=CLOSED.draw(E.probs(head,features,.8),u)
        fix=C.CENTRES[pick,None]
        g=model.perception.sharp(M.crop(d['frames'][:,t],fix[:,0]))[:,None]
        fine_noisy=M.context_noise((g,),signal,gen)[0]
        cache=M.context_pass(den,(p,g,v),pre,mem,fix,cache,cfg,gen,prepared=(p_noisy,fine_noisy,v_noisy))
        _,rs=model.record.scan(model.record.input(p,g,fix),d['first'][:,sl],raw)
        _,ns=model.record.scan(model.record.input(p_noisy,fine_noisy,fix),d['first'][:,sl],noisy)
        raw,noisy=rs[:,0],ns[:,0]
        emb=model.belief.percept_embed(M.Percept(p,g,v,fix),rs)
        y,carry=model.belief(model.belief.tokens(emb,*(d[name][:,sl] for name in ('reward','terminated','action'))),carry)
        belief=y[:,-1:]
    return [({"t":cache["t"],"kv":[tuple(z[i:i+1] for z in kv) for kv in cache["kv"]]},
             M.carry_rows(carry,torch.tensor([i])),belief[i:i+1],raw[i:i+1],noisy[i:i+1],shapes)
            for i in range(len(roots))]


@torch.inference_mode()
def rollout(model,cfg,warms,actions,head,seed,fast=True,events=False,reuse_projection=False):
    """Fixed-horizon replay, including continuation through death as in the archived event judge."""
    cache,carry,belief,raw,noisy,shapes=stack_snaps(warms)
    batch,horizon=actions.shape
    gen=torch.Generator().manual_seed(seed)
    eye=torch.Generator().manual_seed(seed+1)
    first=torch.zeros(batch,1,dtype=torch.bool)
    den=model.denoiser
    k=den.k_max
    tc=cfg["edm"]["shortcut"]["context_signal"]
    tokens,ready,looks=[],[],[]
    native=den.step
    for t in range(horizon):
        action=torch.as_tensor(actions[:,t:t+1])
        mem=model.belief.memory(belief),noisy[:,None]
        prelook=True
        def choose(p,v):
            nonlocal prelook
            prelook=False
            p,v=M.context_noise((p,v),tc/k,eye)
            u=torch.rand(batch,generator=eye)
            if head is None:
                pick=(u*49).long()
            else:
                code=torch.full_like(action,M.shortcut_code(tc,k.bit_length()-1,k))
                x=E.features(den,p,v,mem[1],code,action,mem[0])
                pick=CLOSED.draw(E.probs(head,x,.8),u)
            return C.CENTRES[pick,None]
        # Only the calls before choosing need no fine output. The cache commit still uses all tokens.
        def step(parts,code,action,mem,focus,past,keep=None,place=None):
            if prelook:
                p,v=physical(den,parts[0],parts[2],code,action,mem,past)
                return (p,None,v),None
            return native(parts,code,action,mem,focus,past,keep,place)
        record_forward=den.record_read.forward
        projected=record_forward(mem[1]) if reuse_projection else None
        def read_record(record):
            assert record is mem[1]
            return projected
        with patch.object(den.record_read,"forward",read_record) if reuse_projection else nullcontext():
            with patch.object(den,"step",step) if fast else nullcontext():
                percept,fix=M.sample(den,shapes,action,mem,C.CENTRES[:1,None].expand(batch,-1,-1),cache,cfg,gen,choose=choose)
            context=M.context_noise(percept,tc/k,gen)
            cache=M.context_pass(den,percept,action,mem,fix,cache,cfg,gen,prepared=context)
        _,q=model.record.scan(model.record.input(*percept[:2],fix),first,raw)
        _,rs=model.record.scan(model.record.input(*context[:2],fix),first,noisy)
        raw,noisy=q[:,0],rs[:,0]
        embed=model.belief.percept_embed(M.Percept(*percept,fix),q)
        h=model.outcome.features(belief[:,0],embed[:,0])
        reward=model.outcome.sample_reward(h,gen)
        done=torch.rand(batch,generator=gen)>model.outcome.cont_logit(h,reward).float().sigmoid()
        if events:
            ready.append(DIAG.ready_cells(model,belief[:,0],percept[0][:,0],percept[2][:,0]))
        tokens.append(percept[0][:,0])
        looks.append(fix[:,0])
        if t+1<horizon:
            nxt=torch.as_tensor(actions[:,t+1:t+2])
            output,carry=model.belief(model.belief.tokens(embed,reward[:,None],done[:,None],nxt),carry)
            belief=output[:,-1:]
    return torch.stack(tokens,1),np.stack(ready,1) if events else None,torch.stack(looks,1)


def clustered_difference(uniform, learned, ids):
    deltas=learned.astype(float)-uniform.astype(float)
    ids=np.asarray(ids)
    keys=np.unique(ids)
    counts=np.array([(ids==key).sum() for key in keys])
    sums=np.array([deltas[ids==key].sum() for key in keys])
    draw=np.random.default_rng(22520).integers(len(keys),size=(4096,len(keys)))
    bounds=np.quantile(sums[draw].sum(1)/counts[draw].sum(1),(.025,.975))
    return {"episodes":len(keys),"n":len(ids),"uniform":float(uniform.mean()),"learned":float(learned.mean()),
            "learned_minus_uniform":[float(deltas.mean()),*bounds.tolist()]}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint",type=Path,required=True)
    p.add_argument("--head",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--panel",choices=("steering","events"),required=True)
    p.add_argument("--batch",type=int,default=8)
    p.add_argument("--threads",type=int,default=4)
    p.add_argument("--rollin",type=int,default=12)
    p.add_argument("--smoke",action="store_true")
    a=p.parse_args()
    torch.set_num_threads(a.threads)
    DIAG.DEV=torch.device("cpu")
    a.out.mkdir(parents=True,exist_ok=True)
    digest=T.file_sha256(a.checkpoint)
    assert torch.load(a.head,weights_only=True,map_location="cpu")["world_sha256"]==digest
    model,cfg=load_world(a.checkpoint,torch.device("cpu"))
    head=E.load_head(a.head)
    eps=D.load_split(cfg)["dev"]
    indices={q.key:i for i,q in enumerate(eps)}
    if a.panel=="steering":
        panel=json.loads(PANEL.read_text())
        if a.smoke:
            panel["trials"]=panel["trials"][:2]
        roots=[(indices[r["key"]],r["frame"]) for r in panel["trials"]]
        schedules={arm:(roots,np.asarray([r["branches"][arm]["keys"] for r in panel["trials"]]))
                   for arm in ("turn","straight","release","late")}
        archive=PANEL
    else:
        archive=ARCHIVE/"rollouts.npz"
        with np.load(archive) as old:
            schedules={}
            for arm,length in (("deaths",67),("energizer",20),("control",67)):
                roots=[tuple(map(int,q)) for q in old[f"starts_{arm}"]]
                if a.smoke:
                    roots=roots[:2]
                    length=3
                keys=np.stack([D.episode_fields(eps[i])["actions_taken"][t-1:t-1+length].numpy() for i,t in roots])
                schedules[arm]=(roots,keys)
    if a.smoke:
        from .optim import CKPT
        assert a.checkpoint.resolve()==CKPT.resolve()
    reader,scared=readers(model,cfg,a.out/"readers.pt",digest,a.smoke)
    clock=perf_counter()
    by_episode={}
    for roots,_ in schedules.values():
        for ep,t in roots:
            by_episode.setdefault(ep,set()).add(t-a.rollin)
    warm={}
    for j,(i,starts) in enumerate(by_episode.items()):
        warm.update({(i,t):snap for t,snap in warm_game(model,cfg,eps,i,starts).items()})
        if j%12==0:
            print("warm",j+1,"/",len(by_episode),"s",round(perf_counter()-clock,1),flush=True)
    if a.smoke:
        roots,keys=next(iter(schedules.values()))
        probe=[warm[i,t-a.rollin] for i,t in roots]
        original=rollout(model,cfg,probe,keys[:,:3],head,22528,fast=False)
        optimized=rollout(model,cfg,probe,keys[:,:3],head,22528)
        torch.testing.assert_close(original[0],optimized[0],atol=1e-3,rtol=1e-3)
        assert torch.equal(original[2],optimized[2])
    # Reuse each policy's acquired factual prefix across counterfactual commands.
    warm_policy={mode:{} for mode in ("uniform","learned")}
    all_roots=sorted({root for roots,_ in schedules.values() for root in roots})
    for j in range(0,len(all_roots),a.batch):
        roots=all_roots[j:j+a.batch]
        common=[warm[i,t-a.rollin] for i,t in roots]
        for mode,store in warm_policy.items():
            paths=factual_rollin(model,cfg,eps,roots,common,head if mode=="learned" else None,22525+j,a.rollin)
            store.update(zip(roots,paths))
        if j%48==0:
            print("acquired prefixes",j+len(roots),"/",len(all_roots),"s",round(perf_counter()-clock,1),flush=True)
    result={}
    rates={}
    for arm,(roots,keys) in schedules.items():
        gathered={mode:[] for mode in ("uniform","learned")}
        for j in range(0,len(roots),a.batch):
            batch_roots=roots[j:j+a.batch]
            seed=22532+j
            for mode in gathered:
                states=[warm_policy[mode][s] for s in batch_roots]
                start=perf_counter()
                tokens,ready,fix=rollout(model,cfg,states,keys[j:j+a.batch],head if mode=="learned" else None,seed,
                                         fast=a.smoke,events=a.panel=="events")
                rates.setdefault(mode,[]).append((perf_counter()-start,int(np.prod(tokens.shape[:2]))))
                with torch.inference_mode():
                    flat=tokens.flatten(0,1)
                    xy=torch.cat([reader.read(z)[0] for z in flat.split(512)]).reshape(*tokens.shape[:2],2).numpy()
                    fright=(scared(flat.flatten(1))[:,0]>0).reshape(tokens.shape[:2]).numpy()
                gathered[mode].append((xy,fright,ready,fix.numpy()))
            if j%32==0:
                print("replay",arm,j+len(batch_roots),"/",len(roots),"s",round(perf_counter()-clock,1),flush=True)
        result[arm]={mode:tuple(None if z[0] is None else np.concatenate(z) for z in zip(*items)) for mode,items in gathered.items()}
    report={"world_sha256":digest,"panel_sha256":T.file_sha256(archive),"smoke":a.smoke,"rollin":a.rollin,
            "native_generation":not a.smoke,
            "steer":{},"events":{},"timing":{k:1000*sum(s for s,_ in v)/sum(n for _,n in v) for k,v in rates.items()},
            "wall_seconds":perf_counter()-clock}
    if a.panel=="steering":
        for mode in ("uniform","learned"):
            report["steer"][mode]=SCORE.measure(panel,{arm:modes[mode][0] for arm,modes in result.items()})
        anchor,factual=SCORE.starts_and_targets(panel,("turn","straight"))
        ids=[r["key"] for r in panel["trials"]]
        def correct(mode,arm):
            first=SCORE.delta(result[arm][mode][0][:,0],anchor)
            true=SCORE.delta(factual[arm][:,0,:2],anchor)
            return np.isfinite(first).all(1)&(SCORE.norm(first)>=1.5)&(SCORE.aim(first,true)>=.85)
        report["paired"]={arm:clustered_difference(correct("uniform",arm),correct("learned",arm),ids)
                          for arm in ("turn","straight")}
        pair=lambda mode:correct(mode,"turn") & correct(mode,"straight")
        report["paired"]["both"]=clustered_difference(pair("uniform"),pair("learned"),ids)
    else:
        for arm,column in (("deaths",2),("energizer",1),("control_ready",2),("control_fright",1)):
            kind=arm.split("_")[0]
            ids=[row[0] for row in schedules[kind][0]]
            def detected(mode):
                signs=result[kind][mode][column]
                return signs[:,2:min(13,signs.shape[1])].any(1) if column==1 else signs.any(1)
            report["events"][arm]=clustered_difference(detected("uniform"),detected("learned"),ids)
    (a.out/f"{a.panel}.json").write_text(json.dumps(report,indent=2)+"\n")
    np.savez(a.out/f"{a.panel}_traces.npz",**{
        f"{arm}_{mode}_{name}": x for arm,modes in result.items() for mode,arrays in modes.items()
        for name,x in zip(("position","frightened","ready","looks"),arrays) if x is not None})
    print(json.dumps(report,indent=2),flush=True)


if __name__=="__main__":
    main()
