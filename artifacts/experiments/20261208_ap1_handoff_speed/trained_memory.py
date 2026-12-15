"""Actual trained four-store continuation and crossed memory validation.

Each optimizer arm starts at the same pretrained world and warmed eye with a fresh
world AdamW. Absolute schedule counters exercise the production 64/256 boundary.
"""
import argparse
import hashlib
import importlib
import json
from pathlib import Path
import sys
import time
from unittest.mock import patch

import numpy as np
import torch

from saccade import model as M, train as T, data as D, predictive_eye as PE, gaze_credit as GC
from . import joint, speed
from .fork import OUT, E

ROOT = OUT / "trained_memory"
REFERENCE = ROOT / "initial"
SEED = 61087
SHORT, LONG = 48, 12
START = 12500 - SHORT
FRAMES = 12800000 - SHORT * 1024
P = 8
LEVELS = (0,2,4,6)


def identity(path):
    return T.file_sha256(path)


def save_json(path, data):
    p = path.with_suffix(".partial")
    p.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")
    p.replace(path)


def setup():
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    PE.Head, PE.select_sites = E.ARM.LookHead, E.ARM.JOINT.sites
    return joint.init()


def train(name):
    out = ROOT / name
    if (out / "weights.pt").exists():
        raise FileExistsError(out)
    out.mkdir(parents=True, exist_ok=True)
    cfg, world = setup()
    if name == "fast":
        speed.install()
    d = cfg["data"]
    assert d["streams"] == 16 and d["accumulate_at_64"] == 2 and d["accumulate_at_256"] == 8
    eps = D.load_split(cfg)["train"]
    streams = D.Streams(eps,16,P,SEED,D.frame_offsets(eps),sensor=cfg["memory"]["sensor"])
    eye = E.load(OUT/"warm.pt")
    eye.update(settings=cfg["fixation"]["predictive_eye"],rung=4,published=eye["candidate"],
               served_version=eye["version"],trace_rows=0,log_bytes=0)
    opt = torch.optim.AdamW(world.param_groups(),lr=cfg["optimizer"]["lr"],betas=tuple(cfg["optimizer"]["betas"]),
                            eps=cfg["optimizer"]["eps"])
    dev = torch.device("cuda")
    torch.manual_seed(SEED)
    stage = dict(model=world.state_dict(),opt=opt.state_dict(),streams=streams.state(),carry=world.belief.initial(16,dev),
                 cache=torch.zeros(16,P+1,cfg["belief"]["width"],device=dev),record=world.record.zero(16,dev),
                 place=world.denoiser.place.empty(16,P,dev),state=dict(frames=FRAMES,update=START,next_ckpt=1),
                 cfg=cfg,world_seed=SEED,fixation_controller=eye,provenance=T.run_provenance(cfg),
                 rng=dict(cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state()))
    T.atomic_checkpoint(stage,out/"latest.pt")
    prior = {k:v.detach().cpu().clone() for k,v in world.denoiser.place.state_dict().items()}
    del world, stage, opt, eye
    torch.cuda.empty_cache()
    active = {}
    releases = []
    class ResearchEye(PE.Controller):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            active["eye"] = self

        def prepare(self,chunk,streams,carry,belief,record,frames,update):
            relative = update - START
            if relative and relative%16==0:
                assert self.version>self.served_version and self.rung==4
                self.published.load_state_dict(self.candidate.state_dict())
                self.served_version = self.version
                releases.append(dict(relative_update=relative,frames=frames,version=self.version))
            return super().prepare(chunk,streams,carry,belief,record,frames,update)
    ts = time.monotonic()
    with patch.object(PE,"Controller",ResearchEye):
        world = T.p1(cfg,SEED,out,updates=START+SHORT+LONG,checkpoints=False,log_every=1)
    torch.cuda.synchronize()
    elapsed = time.monotonic()-ts
    rows = list(map(json.loads,(out/"log.jsonl").read_text().splitlines()))
    assert len(rows) == SHORT+LONG and rows[-1]["frames"] == 12800000+4096*LONG
    assert len([r for r in rows if r["steps"]==64]) == SHORT
    stats = {}
    for size in (64,256):
        selected = [r for r in rows if r["steps"]==size]
        times = [r["sec_per_update"] for r in selected[1:]]
        stats[size] = dict(total_updates=len(selected),warm_updates=len(times),mean=float(np.mean(times)),
                           median=float(np.median(times)),p90=float(np.quantile(times,.9)),times=times)
    trace = np.fromfile(out/"predictive_gaze.bin",dtype=PE.TRACE)
    teacher = list(map(json.loads,(out/"predictive_gaze.jsonl").read_text().splitlines()))
    assert len(trace)==1024*SHORT+4096*LONG and teacher[-1]["learned_fraction"]==.8
    assert [r["relative_update"] for r in releases]==[16,32,48]
    last = world.denoiser.place.state_dict()
    move = {k:float((v.detach().cpu().float()-prior[k].float()).norm()) for k,v in last.items()}
    T.atomic_checkpoint(dict(model=world.state_dict(),cfg=cfg),out/"weights.pt")
    T.atomic_checkpoint(active["eye"].state(),out/"eye.pt")
    save_json(out/"timing.json",dict(shape=stats,total_seconds=elapsed,frames=len(trace),eye=teacher[-1],releases=releases,
                                      parameter_change=move,peak_gib=torch.cuda.max_memory_allocated()/2**30,
                                      pretrained_sha256=identity(joint.E.HERE.parent/"20261202_t3_shared_stores/run/main/model_3000.pt")))
    print("finished",name,elapsed,{k:v["mean"] for k,v in stats.items()},flush=True)


@torch.no_grad()
def evaluate(name, fast_evaluation=False, learned_gaze=False, own_gaze=False):
    out = ROOT / name
    out.mkdir(parents=True,exist_ok=True)
    cfg, world = setup()
    if name != "initial":
        ck = E.load(out/"weights.pt")
        assert ck["cfg"] == cfg
        world.load_state_dict(ck["model"])
        del ck
    if fast_evaluation:
        speed.install()
    world.eval().requires_grad_(False)
    den, place = world.denoiser,world.denoiser.place
    tag = "fast_evaluation" if fast_evaluation else "native_evaluation"
    if own_gaze and (name=="initial" or not learned_gaze):
        raise ValueError("own gaze requires a trained arm and --learned-gaze")
    suffix = "_own100" if own_gaze else "_acquired100" if learned_gaze else ""
    tag += suffix
    location = importlib.import_module("artifacts.experiments.20261203_place_canonical.parity")
    episodes = [e for e in D.load_split(cfg)["dev"] if e.T>=256]
    episodes = [episodes[i] for i in np.random.default_rng(23912).choice(len(episodes),48,replace=False)]
    with np.load(location.T3.W.S.LABELS/"s0_dev_labels.npz") as z:
        offsets=np.r_[0,np.cumsum(z["ep_T"]+1)]
        lookup={k:v for k,v in zip(zip(z["ep_shard"],z["ep_slot"]),offsets)}
    labels=location.T3.label_tables(episodes,[lookup[(e.shard,e.slot)] for e in episodes],place.window+1,8)
    ref_suffix="" if own_gaze else suffix
    reference=None if name=="initial" else np.load(REFERENCE/f"targets{ref_suffix}.npz")
    gaze_tape = None
    roll = None
    if learned_gaze:
        if name == "initial" or own_gaze:
            from saccade.gaze_rollout import Rollout
            head = E.ARM.LookHead(2*den.W).cuda().eval()
            ck = E.load(out/"eye.pt" if own_gaze else OUT/"warm.pt")
            head.load_state_dict(ck["candidate"])
            roll = Rollout(world,head,ck["mean"].cuda(),ck["std"].cuda(),
                           torch.tensor(ck["settings"]["temperature"],device="cuda"),
                           torch.ones((),device="cuda"),32,True)
            gaze_tape = np.zeros((len(episodes),256,2),np.int64)
        else:
            gaze_tape = np.load(REFERENCE/"acquired100_looks.npy")
    data,targets=[],[]
    external=[]
    stats = dict(gate_norms=[float(w.norm()) for w in place.gate],delta_read_sq=0.,prior_read_sq=0.)
    dev=torch.device("cuda")
    t0=time.monotonic()
    for start in range(0,len(episodes),4):
        n=4
        carry=world.belief.initial(n,dev)
        cache=torch.zeros(n,P+1,256,device=dev)
        record=world.record.zero(n,dev)
        state=place.empty(n,P,dev)
        fix=(D.fixation_prior(np.random.default_rng(24119+start),(n,257)) if gaze_tape is None or roll is not None
             else gaze_tape[start:start+n])
        for left in range(0,256,64):
            source=[[None if t<0 else (i+start,i+1,t,*fix[i,t]) for t in range(left-P,left+64)] for i in range(n)]
            chunk=D.gather(episodes,source,sensor=cfg["memory"]["sensor"])
            if roll is not None:
                seed=193315+start*37+left
                gx=torch.Generator(device=dev).manual_seed(seed)
                tensors=T.tensors(chunk,dev)
                u=torch.rand((n,64),device=dev,generator=gx,dtype=torch.float64)
                credit=GC.Credit(chunk,np.empty((0,2),int),seed,dev)
                take,_=roll(tensors,P,carry,cache,record,u,cfg["edm"]["shortcut"]["context_signal"],seed+1,credit)
                chosen=PE.C.CENTRES[take.cpu()].numpy()
                fix[:,left:left+64]=chosen
                gaze_tape[start:start+n,left:left+64]=chosen
                chunk["fixation"][:,P:]=chosen
            def scorer(den,x0,pa,memory,fixation,uid,valid,*args,place=None,**kw):
                run=place
                mem=run.mem
                gen=torch.Generator(device=dev).manual_seed(63617+start*37+left)
                M.place_context(den,x0,pa,memory,fixation,uid,valid,run,cfg,gen)
                if left==0:
                    return torch.zeros_like(valid,dtype=torch.float32)
                conds={}
                with torch.autocast("cuda",enabled=False):
                    features=[mem.feature(s,mem.location.phase(run.pos)) for s in range(len(mem.stores))]
                priors={s:mem.tokens((q@mem.stores[s].W2_0.T)*valid[...,None],fixation)
                        for s,q in enumerate(features)}
                for s in run.reads:
                    stats["delta_read_sq"]+=float((run.reads[s].float()-priors[s].float()).square().mean())
                    stats["prior_read_sq"]+=float(priors[s].float().square().mean())
                lane=torch.arange(n,device=dev).repeat_interleave(8)
                ti=P+torch.arange(3,64,8,device=dev).repeat(n)
                win=ti[:,None]+torch.arange(-P,1,device=dev)
                take=lambda z:z[lane[:,None],win]
                clean=tuple(take(z) for z in x0)
                tgt=[z[:,-1].float().cpu().numpy() for z in clean]
                row=len(data)
                if reference is None:
                    targets.append(tgt)
                    shared=tgt
                else:
                    shared=[reference[k][32*row:32*(row+1)] for k in ("p","g","v")]
                    if own_gaze:
                        # Glimpse targets are from different physical sites across own policies.
                        # The coarse/lighting targets still depict exactly the same real observation.
                        shared[1]=tgt[1]
                parent=lane.cpu().numpy()+start
                ts=ti.cpu().numpy()+left-P
                kind=np.stack([labels[e]["kind"][t] for e,t in zip(parent,ts)])
                exact=np.array([labels[e]["exact_at"][t]>=0 for e,t in zip(parent,ts)])
                inbounds = np.stack([((labels[e]["pos"][t]+np.stack((location.T3.KR,location.T3.KC),1))>=0).all(1)
                                     & ((labels[e]["pos"][t]+np.stack((location.T3.KR,location.T3.KC),1))<64).all(1)
                                     for e,t in zip(parent,ts)])
                masks={"archived_exact":(kind==2)&exact[:,None],"archived_shifted":(kind==2)&~exact[:,None],
                       "archived":kind==2,"new":(kind==3)&inbounds,"recent":kind==1,"previous":kind==0}
                for mode,rd in (("intact",run.reads),("empty",priors)):
                    conds[mode]=M.PlaceReads(mem,{s:take(v) for s,v in rd.items()})
                y={f"count/{k}":v.sum(-1) for k,v in masks.items()}
                y.update(ep=parent,ts=ts)
                for level in LEVELS:
                    sig=torch.full((len(ti),P+1),cfg["edm"]["shortcut"]["context_signal"],device=dev,dtype=torch.long)
                    sig[:,-1]=level
                    scale=sig.float()/den.k_max
                    code=M.shortcut_code(sig,torch.full_like(sig,den.k_max.bit_length()-1),den.k_max)
                    noise=[torch.randn(z.shape,device=dev,generator=gen) for z in clean]
                    noisy=tuple((M._bcast(scale,z)*z.float()+(1-M._bcast(scale,z))*r).to(z.dtype) for z,r in zip(clean,noise))
                    aux=(take(pa),tuple(take(z) for z in memory),take(fixation),take(uid),take(valid))
                    for mode,rd in conds.items():
                        pred=[z[:,-1].float().cpu().numpy() for z in den(noisy,(code,code),*aux,rd)]
                        for prefix,truth in (("own",tgt),("shared",shared)):
                            err=[(q-r)**2 for q,r in zip(pred,truth)]
                            w=.1+.9*level/den.k_max
                            measures={"full":sum(z.reshape(len(z),-1).sum(-1) for z in err),
                                      "physical":err[0].reshape(len(err[0]),-1).sum(-1),
                                      "lighting":err[2].reshape(len(err[2]),-1).sum(-1)}
                            for k,v in masks.items():
                                measures[k]=(err[0][:,:63].sum(-1)*v).sum(-1)
                            for k,z in measures.items():
                                key=f"{prefix}/{mode}/{k}"
                                y[key]=y.get(key,0.)+w*z
                data.append(y)
                return torch.zeros_like(valid,dtype=torch.float32)
            with patch.object(M,"shortcut_loss",scorer):
                terms,carry,cache,record,state=T.p1_losses(world,chunk,carry,cache,None,cfg,np.zeros(n,bool),1,
                                                             record=record,place=state)
            if left:
                external.append(dict(start_group=start//n,left=left,
                                     **{k:float(terms[k]) for k in ("tsp","rec","reward","cont","reward_forecast_1","reward_forecast","cont_forecast")}))
        print(name,tag,"episodes",start+n,flush=True)
    joined={k:np.concatenate([r[k] for r in data]) for k in data[0]}
    np.savez_compressed(out/f"{tag}.npz",**joined)
    if reference is None:
        np.savez_compressed(out/f"targets{suffix}.npz",**{k:np.concatenate([r[i] for r in targets]) for i,k in enumerate(("p","g","v"))})
    if roll is not None:
        np.save(out/f"{'own100' if own_gaze else 'acquired100'}_looks.npy",gaze_tape)
    assert stats["delta_read_sq"]>0 and min(stats["gate_norms"])>0
    save_json(out/f"{tag}.json",dict(episodes=[e.key for e in episodes],requests=len(joined["ep"]),learned_gaze=learned_gaze,
                                      own_candidate_gaze=own_gaze,seconds=time.monotonic()-t0,**stats))
    save_json(out/f"{tag}_external.json",external)


def load_np(name,tag="native_evaluation"):
    parent=REFERENCE if name=="initial" else ROOT/name
    with np.load(parent/f"{tag}.npz") as src:
        return dict(src)


def report_own():
    arms=("native","fast")
    z={arm:load_np(arm,"native_evaluation_own100") for arm in arms}
    for key in ("ep","ts",*[s for s in z["native"] if s.startswith("count/")]):
        np.testing.assert_array_equal(z["native"][key],z["fast"][key])
    ep=z["native"]["ep"]
    episodes=np.unique(ep)
    draws=np.random.default_rng(49221).integers(len(episodes),size=(6000,len(episodes)))
    def ratio(a,b):
        sums=np.stack([[x[ep==e].sum(dtype=np.float64) for e in episodes] for x in (a,b)])
        boot=sums[:,draws].sum(-1)
        return [float(100*(sums[0].sum()/sums[1].sum()-1)),*(100*np.quantile(boot[0]/boot[1]-1,[.025,.975])).tolist()]
    measures={}
    for k in ("physical","lighting","previous","recent","archived","archived_exact","archived_shifted","new"):
        measures[k]={"common_target_fast_vs_native":ratio(z["fast"][f"shared/intact/{k}"],z["native"][f"shared/intact/{k}"])}
        for arm in arms:
            measures[k][f"{arm}_intact_vs_empty"]=ratio(z[arm][f"own/intact/{k}"],z[arm][f"own/empty/{k}"])
    tapes={arm:np.load(ROOT/arm/"own100_looks.npy") for arm in arms}
    start=np.load(ROOT/"initial/acquired100_looks.npy")
    heads={}
    for arm in arms:
        v=E.load(ROOT/arm/"eye.pt")
        delta=sum((x-v["published"][k]).double().square().sum().item() for k,x in v["candidate"].items())
        heads[arm]=dict(candidate=v["version"],served=v["served_version"],l2_shift=delta**.5,
                        disagreement_from_start=float((tapes[arm]!=start).any(-1).mean()),
                        candidate_sha=identity(ROOT/arm/"eye.pt"))
    result=dict(episodes=len(episodes),requests=len(ep),gaze_frames=int(np.prod(start.shape[:2])),
                final_tape_disagreement=float((tapes["native"]!=tapes["fast"]).any(-1).mean()),
                heads=heads,metrics=measures)
    save_json(ROOT/"report_own100.json",result)
    print(json.dumps(result,indent=2))


def report(learned_gaze=False):
    suffix="_acquired100" if learned_gaze else ""
    tag="native_evaluation"+suffix
    native,fast=load_np("native",tag),load_np("fast",tag)
    initial=load_np("initial",tag)
    cross=load_np("fast","fast_evaluation"+suffix) if (ROOT/"fast"/f"fast_evaluation{suffix}.npz").exists() else None
    for z in (fast,initial)+(tuple() if cross is None else (cross,)):
        for k in ("ep","ts",*[q for q in native if q.startswith("count/")]):
            np.testing.assert_array_equal(native[k],z[k])
    ep=native["ep"]
    episodes=np.unique(ep)
    draws=np.random.default_rng(49221).integers(len(episodes),size=(6000,len(episodes)))
    def ratio(a,b):
        sums=np.stack([[x[ep==e].sum(dtype=np.float64) for e in episodes] for x in (a,b)])
        intervals=sums[:,draws].sum(-1)
        return [float(100*(sums[0].sum()/sums[1].sum()-1)),*(100*np.quantile(intervals[0]/intervals[1]-1,[.025,.975])).tolist()]
    metrics={}
    scored=("full","archived","archived_exact","archived_shifted","new","recent","previous")
    if all("own/intact/physical" in z for z in (initial,native,fast)):
        scored+=("physical","lighting")
    for k in scored:
        p=lambda x,mode,ref="own":x[f"{ref}/{mode}/{k}"]
        metrics[k]=dict(cells=int(native["count/"+k].sum()) if "count/"+k in native else None,
                        start_intact_vs_empty=ratio(p(initial,"intact"),p(initial,"empty")),
                        native_intact_vs_empty=ratio(p(native,"intact"),p(native,"empty")),
                        fast_intact_vs_empty=ratio(p(fast,"intact"),p(fast,"empty")),
                        fast_vs_native=ratio(p(fast,"intact"),p(native,"intact")),
                        own_target_native_vs_initial=ratio(p(native,"intact"),p(initial,"intact")),
                        own_target_fast_vs_initial=ratio(p(fast,"intact"),p(initial,"intact")),
                        common_target_fast_vs_native=ratio(p(fast,"intact","shared"),p(native,"intact","shared")),
                        common_target_native_vs_initial=ratio(p(native,"intact","shared"),p(initial,"intact","shared")),
                        common_target_fast_vs_initial=ratio(p(fast,"intact","shared"),p(initial,"intact","shared")),
                        inference_only_cross=ratio(p(cross,"intact"),p(fast,"intact")) if cross is not None else None)
    result={"requests":len(ep),"episodes":len(episodes),"metrics":metrics}
    external={a:(REFERENCE if a=="initial" else ROOT/a)/f"{tag}_external.json" for a in ("initial","native","fast")}
    if all(p.exists() for p in external.values()):
        external={a:json.loads(p.read_text()) for a,p in external.items()}
        groups=np.array([r["start_group"] for r in external["initial"]])
        assert len(groups)==36
        sampled=np.random.default_rng(822421).integers(12,size=(6000,12))
        result["grounded"]={}
        for k in ("tsp","rec","reward","cont","reward_forecast_1","reward_forecast","cont_forecast"):
            values={}
            for arm,rows in external.items():
                np.testing.assert_array_equal(groups,[r["start_group"] for r in rows])
                x=np.array([r[k] for r in rows])
                values[arm]=np.array([x[groups==g].mean() for g in range(12)])
            cell={"raw":{a:float(x.mean()) for a,x in values.items()}}
            for n,d in (("native","initial"),("fast","initial"),("fast","native")):
                ratio_draws=values[n][sampled].mean(1)/values[d][sampled].mean(1)
                cell[f"{n}_vs_{d}"]=[float(100*(values[n].mean()/values[d].mean()-1)),*(100*np.quantile(ratio_draws-1,[.025,.975])).tolist()]
            result["grounded"][k]=cell
    for mode in ("native","fast"):
        v=json.loads((ROOT/mode/"timing.json").read_text())
        a,b=v["shape"]["64"]["mean"],v["shape"]["256"]["mean"]
        result[mode]={"short_s":a,"long_s":b,"warm_train_hours":(12500*a+3125*b)/3600,
                      "peak_gib":v["peak_gib"],"frames":v["frames"]}
    x,y=(np.fromfile(ROOT/n/"predictive_gaze.bin",PE.TRACE) for n in ("native","fast"))
    for k in ("time","episode"):np.testing.assert_array_equal(x[k],y[k])
    result["gaze_disagreement"]=float((x["window"]!=y["window"]).mean())
    save_json(ROOT/f"report{suffix}.json",result)
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=("train","evaluate","report"))
    parser.add_argument("arm",nargs="?",choices=("initial","native","fast"))
    parser.add_argument("--fast-evaluation",action="store_true")
    parser.add_argument("--learned-gaze",action="store_true")
    parser.add_argument("--own-gaze",action="store_true")
    args=parser.parse_args()
    sys.argv=sys.argv[:1]  # Legacy checkpoint mapper imports experiment scripts.
    if args.action=="train":train(args.arm)
    elif args.action=="evaluate":evaluate(args.arm,args.fast_evaluation,args.learned_gaze,args.own_gaze)
    elif args.own_gaze:report_own()
    else:report(args.learned_gaze)
