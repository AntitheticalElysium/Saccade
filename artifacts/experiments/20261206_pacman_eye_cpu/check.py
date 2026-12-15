"""Check pre-look feature isolation and the v3 history wiring on CPU."""

import argparse
import copy
import json
from pathlib import Path

import torch

from saccade import chooser as C, gaze_rollout as E, model as M
from artifacts.pacman_display.world import load_world

from .measure import NATIVE, RUN, panel, prepare, reward_matrix, visuals


@torch.inference_mode()
def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint",type=Path,default=NATIVE)
    args=ap.parse_args()
    torch.set_num_threads(2)
    model, cfg = load_world(args.checkpoint,torch.device("cpu"))
    cfg=copy.deepcopy(cfg)
    cfg["record"]["noisy_denoiser"]=False
    cases=panel(cfg,"cal",2)
    v2=prepare(model,cfg,cases,120646)
    adjusted=copy.deepcopy(cfg)
    adjusted["record"]["noisy_denoiser"]=True
    noisy=prepare(model,adjusted,cases,120646)
    for key in ("rs","belief"):
        torch.testing.assert_close(v2[key],noisy[key],rtol=0,atol=0)
    for x,y in zip(v2["inputs"],noisy["inputs"]):
        torch.testing.assert_close(x,y,rtol=0,atol=0)
    assert not torch.equal(v2["ri"],noisy["ri"])
    den=model.denoiser
    n=len(cases)
    t=int(v2["t"][0]); actual=v2["obs"].fix[:,t:t+1]
    code=torch.full((n,1),M.shortcut_code(cfg["edm"]["shortcut"]["context_signal"],den.k_max.bit_length()-1,den.k_max))
    held=[]
    def take(_, __, z):
        held.append(z[:,0,:M.N])
    hook=den.final_norm.register_forward_hook(take)
    try:
        den.step(v2["inputs"],code,v2["data"]["prev_action"][:,t:t+1],v2["mem"],actual,den.new_cache())
        p,g,v=v2["inputs"]
        altered=(p,g+20,v)
        den.step(altered,code,v2["data"]["prev_action"][:,t:t+1],v2["mem"],actual,den.new_cache())
    finally:
        hook.remove()
    torch.testing.assert_close(held[0],held[1],rtol=0,atol=0)
    diff=float((E.take_windows(held[0],C.WIN)-v2["feature"]).abs().max())
    assert diff<2e-5
    w=torch.tensor([[0,9,24,48]]).expand(n,-1)
    a=visuals(model,adjusted,noisy,w,torch.full((n,),24),120647)
    b=visuals(model,adjusted,noisy,w.flip(1),torch.full((n,),24),120647).flip(1)
    r=reward_matrix(model,noisy,w)
    torch.testing.assert_close(a,b,rtol=1e-5,atol=5e-5)
    torch.testing.assert_close(r[...,0],a[...,0],rtol=1e-5,atol=5e-5)
    report=dict(cpu_width_parity_max=diff,own_glimpse_invariant=True,raw_state_and_belief_unchanged=True,
                changed_denoiser_record=True,look_order_invariant=True,checkpoint=str(args.checkpoint),
                inference_flag_tested_both_ways=True)
    RUN.mkdir(parents=True,exist_ok=True)
    (RUN/"wiring.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2),flush=True)


if __name__=="__main__":
    main()
