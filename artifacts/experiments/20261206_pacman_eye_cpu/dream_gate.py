"""CPU integration check for choosing a gaze between the coarse draw and the glimpse."""

import argparse
import copy
from dataclasses import fields
import importlib
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch

from saccade import chooser as C, data as D, model as M, train as T
from artifacts.pacman_display.world import WorldSession, load_world

from .closed import draw
from .fit_and_read import load
from .measure import CONSERVATIVE, NATIVE, ROOT, RUN, features, load_head, probs


@torch.inference_mode()
def fork(warm):
    """Share frozen parameters while giving each arm its own warmed runtime state."""
    state = copy.copy(warm)
    state.rng = copy.deepcopy(warm.rng)
    state.gen = torch.Generator(device=warm.device).set_state(warm.gen.get_state())
    state.cache = dict(t=warm.cache["t"], kv=[tuple(x.clone() for x in pair) for pair in warm.cache["kv"]])
    state.carry = tuple(type(z)(*(getattr(z,f.name).clone() for f in fields(z))) for z in warm.carry)
    state.pending = tuple(x.clone() for x in warm.pending)
    state.record = warm.record.clone()
    if hasattr(warm,"noisy_record"):
        state.noisy_record = warm.noisy_record.clone()
    return state


@torch.inference_mode()
def apply(world, command, head, eye_gen, choose_mode="learned"):
    original = M.sample
    capture = {}

    def do_sample(den, shapes, action, memory, fix, cache, cfg, gen=None):
        def choose(p, v):
            if choose_mode == "same_then_report" or head is None:
                return fix
            tc = cfg["edm"]["shortcut"]["context_signal"]
            tau = tc / den.k_max
            pc, vc = M.context_noise((p,v),tau,eye_gen)
            code = torch.full_like(action,M.shortcut_code(tc,den.k_max.bit_length()-1,den.k_max))
            x=features(den,pc,vc,memory[1],code,action,memory[0])
            distribution=probs(head,x)
            look=draw(distribution,torch.rand((len(x),),generator=eye_gen))
            return C.CENTRES[look,None]
        visual,selected=original(den,shapes,action,memory,fix,cache,cfg,gen,choose=choose)
        capture["fix"]=selected[0,0].tolist()
        # The session commits the same physical draw with the fine observation at this location.
        fix.copy_(selected)
        return visual

    with patch.object(M,"sample",do_sample):
        observation=world.step(command)
    return observation,capture["fix"]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--count",type=int,default=8)
    p.add_argument("--steps",type=int,default=8)
    p.add_argument("--threads",type=int,default=4)
    p.add_argument("--smoke",action="store_true")
    p.add_argument("--head",type=Path,default=RUN/"local_refit.pt")
    p.add_argument("--checkpoint",type=Path,default=NATIVE)
    p.add_argument("--reader",type=Path,help="Factual position tracker trained for this checkpoint")
    p.add_argument("--no-transfer",action="store_true")
    args=p.parse_args()
    torch.set_num_threads(args.threads)
    model,cfg=load_world(args.checkpoint,torch.device("cpu"))
    eps=D.load_split(cfg)["dev"]
    by_key={ep.key:i for i,ep in enumerate(eps)}
    sites=[(key,t) for key,t,kind in load("dev")["position"] if kind=="ordinary" and t+args.steps<=eps[by_key[key]].T][:args.count]
    r=importlib.import_module("artifacts.experiments.20261204_ap1p_world_test.diagnose").Tracker().eval()
    if args.reader is None and args.checkpoint.resolve()!=NATIVE:
        p.error("Supply the matching factual --reader for a different world checkpoint")
    reader=args.reader or ROOT/"20261204_ap1_pacman_v2/run/diagnose/readers.pt"
    reader_state=torch.load(reader,weights_only=True,map_location="cpu")
    r.load_state_dict(reader_state.get("tracker",reader_state))
    with np.load(ROOT/"20261204_pacman_corpus_v2/run/positions_v2.npz") as q:
        offset=dict(zip(q["keys"],np.r_[0,np.cumsum(q["lengths"])]))
        real=q["pos"]
    heads={"uniform":None,"pacman_refit":load_head(args.head)}
    if not args.no_transfer:
        heads["craftax_candidate"]=load_head(CONSERVATIVE)
    assert torch.load(args.head,weights_only=True,map_location="cpu")["world_sha256"]==T.file_sha256(args.checkpoint)
    for key,t in sites[:1]:
        warm=WorldSession(model,cfg,eps,by_key[key],t,120649)
        u,v=fork(warm),fork(warm)
        action=int(D.episode_fields(eps[by_key[key]])["actions_taken"][t-1])
        baseline=u.step(action)
        observed,_=apply(v,action,None,torch.Generator().manual_seed(2),choose_mode="same_then_report")
        torch.testing.assert_close(baseline.periphery,observed.periphery,atol=0,rtol=0)
        assert (baseline.reward,baseline.terminal)==(observed.reward,observed.terminal)
        assert torch.equal(u.gen.get_state(),v.gen.get_state())
    if args.smoke:
        print("CPU same-fixation dream wrapper matches the underlying world exactly",flush=True)
        return
    trajectories={mode:[] for mode in heads}
    seconds={mode:[] for mode in heads}
    windows={mode:[] for mode in heads}
    for j,(key,t) in enumerate(sites):
        e=by_key[key]
        actions=D.episode_fields(eps[e])["actions_taken"][t-1:t-1+args.steps]
        warm=WorldSession(model,cfg,eps,e,t,120651+j)
        for mode,head in heads.items():
            world=fork(warm)
            eye_gen=torch.Generator().manual_seed(120661+j)
            xy=np.full((args.steps,2),np.nan)
            for i,key_id in enumerate(actions):
                start=perf_counter()
                obs,fix=apply(world,int(key_id),head,eye_gen)
                seconds[mode].append(perf_counter()-start)
                with torch.inference_mode():
                    xy[i]=r.read(obs.periphery[None].float())[0][0].numpy()
                windows[mode].append(fix)
                if obs.terminal:
                    break
            trajectories[mode].append(xy)
        print("dream eye sites",j+1,"/",len(sites),flush=True)
    truth=np.stack([real[offset[k]+t:offset[k]+t+args.steps] for k,t in sites])
    rep={"headless_same_fixation_parity":True,"sites":len(sites),"steps":args.steps,"arms":{}}
    for mode,val in trajectories.items():
        error=np.stack(val)-truth
        error[...,0]=(error[...,0]+112)%224-112
        d=np.linalg.norm(error,axis=-1)
        rep["arms"][mode]={"median_cpu_world_ms":float(np.median(seconds[mode])*1000),
                            "within_8px":(d<=8).mean(0).tolist(),"detected":np.isfinite(d).mean(0).tolist(),
                            "mean_look":np.mean(windows[mode],axis=0).tolist(),"steps_committed":len(seconds[mode])}
    (RUN/"dream_gate.json").write_text(json.dumps(rep,indent=2)+"\n")
    print(json.dumps(rep,indent=2),flush=True)


if __name__=="__main__":
    main()
