"""Frozen same-history eye credit for joint reward and continuation, in both domains."""
import argparse
import importlib
import json
from pathlib import Path
from types import MethodType

import numpy as np
import torch
from torch.nn import functional as F

from saccade import chooser as C, data as D, gaze_credit as GC, model as M, train as T

from .teacher import scores as joint_scores

HERE = Path(__file__).resolve().parent
RUN = HERE / "run"
EXPS = HERE.parent
BASE = EXPS / "20261116_p15/run/ckpt_10.pt"
CRAFT = EXPS / "20261203_past_glimpse_route/run/route/chooser/model_3000.pt"
PAC = EXPS / "20261207_ap1p4_finetune/run/regraded/ckpt_32.pt"
OLD_CRAFT_EYE = EXPS / "20261203_predictive_look/run/head_120501.pt"
PROBES = importlib.import_module("artifacts.experiments.20261206_pacman_eye_cpu.measure")

WARM = 48


def load(domain):
    path = PAC if domain == "pacman" else CRAFT
    src = torch.load(path, weights_only=False, map_location="cpu", mmap=True)
    cfg = src["cfg"] if domain == "pacman" else torch.load(BASE, weights_only=False, map_location="cpu", mmap=True)["cfg"]
    model = M.M0(cfg).eval().requires_grad_(False)
    state = src["model"]
    if domain == "craftax":
        # The eight-block eye and outcome probe read the record and current physical stream.
        # They never call the separate T3 render reader or old look-token teacher.
        state = {k: state[k] for k in model.state_dict()}
        for block in model.denoiser.blocks:
            block.past = block.temporal
    model.load_state_dict(state)
    if cfg["belief"].get("mixer") == "mamba3":
        ref = importlib.import_module("artifacts.experiments.20261119_increment_localization.localize")
        for mixer in model.belief.mixers:
            mixer.forward = MethodType(ref.mamba3_cpu, mixer)
    else:
        for mixer in model.belief.mixers:
            mixer.backend = "reference"
    if domain == "pacman":
        old = src["fixation_controller"]
        saved = dict(head=old["published"], mean=old["mean"], std=old["std"], scale=old["scale"],
                     temperature=old["settings"]["temperature"], version=old["served_version"])
    else:
        old = torch.load(OLD_CRAFT_EYE, weights_only=True, map_location="cpu")
        saved = {k:old[k] for k in ("head","mean","std","scale")}
        saved.update(temperature=.125,version="original eight-block")
    return model,cfg,saved,path


def select(eps, count, seed):
    gen = np.random.default_rng(seed)
    selected = []
    used = set()
    ordered = gen.permutation(len(eps))
    for idx in ordered:
        e = eps[idx]
        group = D.episode_fields(e)
        done = group["terminated"].numpy().astype(bool)
        eligible = np.flatnonzero(done)+1
        eligible = eligible[eligible>=WARM+14]
        if len(eligible):
            term = int(eligible[-1])
            early = term-int(gen.integers(4,13))
            if done[early-1]:
                continue
            selected.extend([(int(idx),term,"terminal"),(int(idx),early,"near_terminal")])
            used.add(idx)
        if len(used)==count:
            break
    for kind in ("ordinary","changed_reward"):
        seen = 0
        # Small fixed monitor banks may share a parent between roles. Distinct splits still
        # use disjoint parents, and the judge resamples at the episode level.
        eligible_order = list(ordered)
        if kind == "changed_reward":
            eligible_order.sort(key=lambda idx: idx in used)
        for idx in eligible_order:
            if idx in used and kind != "changed_reward":
                continue
            e = eps[idx]
            fields = D.episode_fields(e)
            reward = fields["rewards"].numpy()
            done = fields["terminated"].numpy().astype(bool)
            js = np.arange(WARM+1,len(done)-1)
            choose = js[~done[js]]
            if kind == "changed_reward":
                choose = choose[reward[choose]!=0]
                negative=choose[reward[choose]<0]
                if len(negative):
                    choose=negative
            if len(choose):
                used.add(idx)
                selected.append((int(idx),int(gen.choice(choose))+1,kind))
                seen+=1
                if seen==count:
                    break
    return selected


@torch.inference_mode()
def outcome_horizon(model, state, clean, horizon):
    data, x, carry = (state[k] for k in ("data","obs","carry"))
    follow = model.belief.percept_embed(
        M.Percept(x.p[:,WARM+1:-1],x.g[:,WARM+1:-1],x.v[:,WARM+1:-1],x.fix[:,WARM+1:-1]),
        clean[:,WARM+1:-1])
    total = []
    n=len(x.p)
    for choices in torch.arange(len(C.CENTRES)).split(4):
        count=len(choices)
        rows=torch.arange(n).repeat_interleave(count)
        gaze=C.CENTRES[choices].repeat(n,1)
        sharp=model.perception.sharp(M.crop(data["frames"][rows,WARM],gaze))
        embed=model.belief.percept_embed(M.Percept(x.p[rows,WARM],sharp,x.v[rows,WARM],gaze),
                                        clean[rows,WARM])
        token=model.belief.tokens(torch.cat((embed[:,None],follow[rows]),1),
                                  *(data[k][rows,WARM:-1] for k in ("reward","terminated","action")))
        z,_=model.belief(token,M.carry_rows(carry,rows))
        forecast=model.outcome.features(z[:,1::2],None)
        r=data["reward"][rows,WARM+1:]
        actual=data["terminated"][rows,WARM+1:]
        value=model.outcome.cont_logit(forecast,r).float()
        out=torch.stack((model.outcome.reward_logp(forecast,r),F.logsigmoid(torch.where(actual,-value,value))),-1)
        assert out.shape[1]==horizon
        total.append(out[:,-1].reshape(n,count,2))
    return torch.cat(total,1)


@torch.inference_mode()
def snapshot(model,cfg,episodes,roots,seed,visual=False,check_joint=False,horizon=1,visual_windows=None):
    n=len(roots)
    eps=[episodes[i] for i,_,_ in roots]
    chosen=D.fixation_prior(np.random.default_rng(seed),(n,WARM+horizon+1))
    recs=[[(j,j+1,t,*f) for t,f in zip(range(at-WARM-horizon,at+1),chosen[j],strict=True)]
          for j,(_,at,_) in enumerate(roots)]
    data=T.tensors(D.gather(eps,recs),torch.device("cpu"))
    x=model.perception(data["frames"],data["fixation"])
    first=data["first"].clone()
    first[:,0]=True
    z0=model.record.zero(n)
    _,clean=model.record.scan(model.record.input(x.p),first,z0)
    signal=cfg["edm"]["shortcut"]["context_signal"]
    tau=signal/model.denoiser.k_max
    gen=torch.Generator().manual_seed(seed+1)
    noise=torch.randn(x.p.shape,generator=gen)
    lnoise=torch.randn(x.v.shape,generator=gen)
    pc,vc=tau*x.p + (1-tau)*noise,tau*x.v + (1-tau)*lnoise
    cfg_record=cfg["record"]
    cap=cfg_record.get("denoiser_noise",0)
    read,_=model.record.scan(model.record.input(x.p+cap*(noise-x.p)),first,z0)
    obs=M.Percept(x.p[:,:WARM],x.g[:,:WARM],x.v[:,:WARM],x.fix[:,:WARM])
    emb=model.belief.percept_embed(obs,clean[:,:WARM])
    tok=model.belief.tokens(emb,*(data[k][:,:WARM] for k in ("reward","terminated","action")))
    y,carry=model.belief(tok,model.belief.initial(n))
    t=torch.full((n,),WARM,dtype=torch.long)
    code=torch.full((n,1),M.shortcut_code(signal,model.denoiser.k_max.bit_length()-1,model.denoiser.k_max))
    bounds=slice(WARM,WARM+1)
    f=PROBES.features(model.denoiser,pc[:,bounds],vc[:,bounds],read[:,bounds],code,data["prev_action"][:,bounds],
                      model.belief.memory(y[:,-1:]))
    state=dict(obs=x,data=data,rs=clean,t=t,carry=carry)
    labels=(PROBES.reward_matrix(model,state,torch.arange(len(C.CENTRES)).expand(n,-1))
            if horizon==1 else outcome_horizon(model,state,clean,horizon)).float()
    truth=data["terminated"][:,-1].cpu().tolist()
    assert truth == [root[2]=="terminal" for root in roots]
    assert torch.isfinite(labels).all()
    if not visual:
        return f.half().cpu(), labels.cpu(), data["reward"][:,-1].float().cpu()
    gnoise=(1-tau)*torch.randn(x.g.shape,generator=gen)
    g=tau*x.g+gnoise
    memory=model.belief.memory(torch.cat((torch.zeros_like(y[:,:1]),y[:,1::2]),1))
    hist=slice(WARM-8,WARM)
    cache=GC.prefix_cache(model.denoiser,(pc[:,hist],g[:,hist],vc[:,hist]),code.expand(n,8),
                          data["prev_action"][:,hist],(memory[:,hist],read[:,hist]),x.fix[:,hist],None)
    probe = torch.randint(len(C.CENTRES),(n,),generator=gen)
    inputs=(pc[:,bounds],gnoise[:,bounds],vc[:,bounds])
    mem=(memory[:,bounds],read[:,bounds])
    predictions=[]
    comparison=torch.arange(len(C.CENTRES)).expand(n,-1)
    if visual_windows is not None:
        comparison=visual_windows
    if check_joint:
        comparison=comparison[:,:4]
    for windows in comparison.split(4,dim=1):
        score_args=(model,cfg,x,data,read,clean,torch.arange(n),t,windows,probe,seed+1001,inputs,mem,cache,carry)
        q=GC.scores(*score_args)
        if check_joint:
            new=joint_scores(*score_args)
            torch.testing.assert_close(q[...,0],labels[:,:4,0],atol=2e-5,rtol=2e-5)
            torch.testing.assert_close(new[...,0]-q[...,0],labels[:,:4,1],atol=2e-5,rtol=2e-5)
            torch.testing.assert_close(new[...,1],q[...,1],atol=0,rtol=0)
            return {"arms":len(q.flatten(0,1)),
                    "max_error_outcome":float((new[...,0]-q[...,0]-labels[:,:4,1]).abs().max()),
                    "max_error_visual":float((new[...,1]-q[...,1]).abs().max())}
        predictions.append(q[...,1])
    return f.half().cpu(), labels.cpu(), torch.cat(predictions,dim=1).cpu()


def write(path,data):
    tmp=path.with_suffix(".tmp")
    torch.save(data,tmp)
    tmp.replace(path)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("domain",choices=("pacman","craftax"))
    p.add_argument("--train",type=int,default=44)
    p.add_argument("--cal",type=int,default=18)
    p.add_argument("--dev",type=int,default=26)
    p.add_argument("--batch",type=int,default=4)
    p.add_argument("--only",choices=("train","monitor","dev"))
    args=p.parse_args()
    torch.set_num_threads(2)
    model,cfg,head,path=load(args.domain)
    split=D.load_split(cfg)
    out=RUN/args.domain
    out.mkdir(exist_ok=True)
    sha=T.file_sha256(path)
    write(out/"reference.pt",dict(**head,digest=sha))
    for i,(label,count) in enumerate((("train",args.train),("monitor",args.cal),("dev",args.dev))):
        if args.only is not None and label != args.only:
            continue
        episodes=split[label]
        global_roots=select(episodes,count,480024+i*13)
        print(label,"panel",len(global_roots),{k:sum(r[2]==k for r in global_roots) for k in
                                                ("terminal","near_terminal","ordinary","changed_reward")},flush=True)
        pieces=[]
        for left in range(0,len(global_roots),args.batch):
            roots=global_roots[left:left+args.batch]
            pieces.append(snapshot(model,cfg,episodes,roots,711112+left+103*i))
            if left%(args.batch*8)==0:
                print(label,left+len(roots),"/",len(global_roots),flush=True)
        if not pieces:
            raise RuntimeError(f"Missing {label} outcomes")
        x,y,r=map(torch.cat,zip(*pieces))
        metadata=[(episodes[j].key,t,k) for j,t,k in global_roots]
        write(out/(label+".pt"),dict(x=x,y=y,reward=r,rows=metadata,digest=sha))
        print(label,"complete",len(x),flush=True)


if __name__=="__main__":
    main()
