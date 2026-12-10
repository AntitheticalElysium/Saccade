"""Measure scoreboard difficulty and the value of looking, with a fixed future target."""

import argparse
import importlib
import json
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from saccade import chooser as C, data as D, model as M
from artifacts.pacman_display.world import load_world


E = importlib.import_module("artifacts.experiments.20261206_pacman_eye_cpu.measure")
A = importlib.import_module("artifacts.experiments.20261206_pacman_eye_cpu.fit_and_read")
J = importlib.import_module("artifacts.experiments.20261204_ap1p_world_test.judge")
OUT = Path(__file__).resolve().parent / "run"
DIGITS = E.ROOT / "20261204_ap1p_world_test" / "run" / "reference.npz"
HUD = (1, 2)
CONTROL = (1, 6)


def fixed(rows, rc):
    return torch.tensor(rc)[None].expand(rows, -1)


def crop_pixels(tiles, side):
    return tiles.reshape(len(tiles),3,3,side,side,3).transpose(2,3).reshape(len(tiles),side*3,side*3,3)


def bounding_box(fix):
    left, top = (fix[1] - 1)*32, (fix[0] - 1)*32
    return top,left


def score_roi(array):
    top,left=bounding_box(HUD)
    return array[:,8-top:16-top,32-left:88-left]


def digits_from_roi(mu, template):
    image = (127.5*(mu.clamp(-1,1)+1)).round().byte().numpy()
    scores=[]
    for region in image:
        frame=np.zeros((288,288,3),np.uint8)
        frame[8:16,32:88] = region
        scores.append(J.read_score(frame,template))
    return np.array(scores)


@torch.inference_mode()
def look_and_predict(model,cfg,anchor,alternative):
    den = model.denoiser
    t = E.PAST
    n = len(anchor["t"])
    idx=cfg["edm"]["shortcut"]["context_signal"]
    tau=idx/den.k_max
    code=torch.full((n,1),M.shortcut_code(idx,den.k_max.bit_length()-1,den.k_max))
    obs,data=anchor["obs"],anchor["data"]
    target = fixed(n,HUD)
    look = fixed(n,CONTROL if alternative == "control" else HUD)
    x = M.crop(data["frames"][:,t], look)
    if alternative == "blurred_digits":
        x = x.clone()
        roi=score_roi(x)
        reduced=F.avg_pool2d(roi.permute(0,3,1,2).float(),4)
        ar=F.interpolate(reduced,scale_factor=4,mode="nearest").permute(0,2,3,1)
        roi.copy_(ar.round().byte())
    g=model.perception.sharp(x)
    cur=M.Percept(obs.p[:,t],g,obs.v[:,t],look)
    ass=model.belief.percept_embed(cur,anchor["rs"][:,t])
    seq=model.belief.tokens(ass[:,None],*(data[k][:,t:t+1] for k in ("reward","terminated","action")))
    y,_=model.belief(seq,anchor["carry"])
    h=model.outcome.features(y[:,1],None)
    reward=model.outcome.reward_logp(h,data["reward"][:,t+1])
    p,eps,v=anchor["inputs"]
    _,kv=den.step((p,eps+tau*g[:,None],v),code,data["prev_action"][:,t:t+1],anchor["mem"],look[:,None],anchor["cache"])
    cache=den.commit(anchor["cache"],kv)
    _,steps,_=M.shortcut_ladder(cfg)
    query=torch.full_like(code,M.shortcut_code(0,steps,den.k_max))
    nxt=den.step(anchor["future"],(code,query),data["prev_action"][:,t+1:t+2],
                 (model.belief.memory(y[:,1:2]),anchor["ri"][:,t+1:t+2]),target[:,None],cache)[0][1][:,0]
    v=obs.v[:,t+1]
    cells=M.window(target)
    mu,scale=model.pixels(model.tsp.reconstruct(nxt,v,cells),v,cells)
    return mu,scale,reward


def intervals(arr, changed):
    m = {"all":np.ones(len(arr),bool),"score_changed":changed,"score_same":~changed}
    return {k:{"n":int(a.sum()),"mean_ci95":A.ci(arr[a])} for k,a in m.items()}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint",type=Path,default=E.NATIVE)
    p.add_argument("--name",choices=("v2","v3_08"),default="v2")
    p.add_argument("--count",type=int,default=64)
    a=p.parse_args()
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    model,cfg=load_world(a.checkpoint,torch.device("cpu"))
    rows=E.panel(cfg,"dev",a.count)
    digits=np.load(DIGITS)["digits"]
    head_types=("score", "control", "blurred_digits", "factual_sharp")
    scored={k:{"pixel_mse":[],"logp":[],"crop_logp":[],"reward":[],"digits":[]} for k in head_types}
    before,after,raw_factual = [],[],[]
    with torch.inference_mode():
        for i in range(0,len(rows),3):
            group=rows[i:i+3]
            state=E.prepare(model,cfg,group,120658+i)
            t=E.PAST
            crop=E.M.crop(state["data"]["frames"][:,t+1],fixed(len(group),HUD))
            y=M.cell_pixels(crop)
            true=score_roi(crop)
            raw_factual.extend(digits_from_roi(true.float()/127.5-1,digits))
            for ep,time,_ in group:
                rewards=D.episode_fields(ep)["rewards"]
                before.append(int(rewards[:time].sum()))
                after.append(int(rewards[:time+1].sum()))
            for name in head_types:
                if name=="factual_sharp":
                    v=state["obs"].v[:,t+1]
                    cells=M.window(fixed(len(group),HUD))
                    g=model.perception.sharp(crop)
                    mu,s=model.pixels(model.tsp.reconstruct(g,v,cells),v,cells)
                    reward=torch.full((len(group),),float('nan'))
                else:
                    mu,s,reward=look_and_predict(model,cfg,state,name)
                native=score_roi(crop_pixels(mu,32))
                err=(native-true.float()/127.5+1).square().mean((1,2,3))
                nll=M.pixel_nll(mu,s,y)
                lp=-score_roi(crop_pixels(nll,32)).mean((1,2,3))
                for k,x in (("pixel_mse",err.numpy()),("logp",lp.numpy()),("crop_logp",-nll.mean((1,2)).numpy()),
                            ("reward",reward.numpy()),("digits",digits_from_roi(native,digits))):
                    scored[name][k].extend(x)
            if i==0 or (i+len(group))%15==0 or i+len(group)==len(rows):
                print(a.name,"HUD scene",i+len(group),"/",len(rows),flush=True)
    truth,prior=np.asarray(after),np.asarray(before)
    eligible=np.asarray(raw_factual)==truth
    changed=prior!=truth
    out={"checkpoint":str(a.checkpoint),"n":len(rows),"changed":int(changed.sum()),"factual_reader_accuracy":float(eligible.mean()),
         "predictions":{},"paired":{}}
    for method,v in scored.items():
        out["predictions"][method]={"score_exact_given_factual_reader":intervals((np.asarray(v["digits"])==truth)[eligible],changed[eligible]),
                                    "score_pixels_logp":intervals(np.asarray(v["logp"]),changed),
                                    "score_rgb_mse":intervals(np.asarray(v["pixel_mse"]),changed)}
    out["copy_previous_score_accuracy"]=intervals((prior==truth)[eligible],changed[eligible])
    for name,comp in (("sharp_HUD_minus_other","control"),("sharp_digits_minus_blurred_digits","blurred_digits")):
        out["paired"][name]={k:intervals(np.asarray(scored["score"][k])-np.asarray(scored[comp][k]),changed)
                             for k in ("logp","crop_logp","reward")}
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/f"{a.name}_hud.json").write_text(json.dumps(out,indent=2)+"\n")
    print(json.dumps(out["paired"],indent=2),flush=True)


if __name__=="__main__":
    main()
