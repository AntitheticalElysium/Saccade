"""Natural-play continuation pilot and paired-history evaluation.

Both training arms start from the same P1.5 and plastic-layer checkpoints.
The joint arm opens the denoiser's outer-loop gradients and continues its
AdamW state. The inner loop still updates fast state only.
"""
import importlib
import inspect
import json
import os
from pathlib import Path
import sys
from collections import defaultdict

import numpy as np
import torch

T = importlib.import_module("artifacts.experiments.20261126_plastic_layer.train")
E = importlib.import_module("artifacts.experiments.20261126_plastic_layer.evaluate")
C = importlib.import_module("artifacts.experiments.20261126_frame_read.continued_stage_b")
HERE = Path(__file__).resolve().parent
OUT = HERE / "run"
SEED = 318015
UPDATES = int(os.environ.get("PL_PILOT_UPDATES", "80"))
N_EPISODES = int(os.environ.get("PL_PILOT_EPISODES", "8"))
MAX_EVENTS = 3
DRAWS = 8


def run_training(arm):
    torch.manual_seed(SEED)
    run = OUT / arm
    run.mkdir(exist_ok=True, parents=True)
    source = inspect.getsource(T.main)
    scope = vars(T).copy()
    scope.update(RUN=run,JOINT=arm=="joint",continued_groups=C.continued_groups, EVAL=E)
    old = """    den.checkpoint = False                                               # the base is frozen: nothing to recompute
    params = list(pl.parameters())
    opt = torch.optim.AdamW(params, lr=SB["lr"], betas=tuple(cfg["optimizer"]["betas"]), eps=cfg["optimizer"]["eps"], weight_decay=0.01)"""
    new = """    den.checkpoint = JOINT and cfg["p1"]["activation_checkpointing"]
    pl.load_state_dict(torch.load(EVAL.RUN / "plastic_2000.pt", map_location=DEV, weights_only=False)["plastic"])
    model_opt = []
    moments = {}
    if JOINT:
        # continued_groups reads the original parameter order. Appended
        # parameter names can be omitted without changing that order.
        class OriginalModel:
            def modules(self):
                return model.modules()
            def named_parameters(self):
                return ((n, p) for n, p in model.named_parameters() if not n.startswith("denoiser.plastic."))
        model_opt, moments = continued_groups(OriginalModel(), ck)
        for grp in model_opt:
            for p in grp["params"]:
                p.requires_grad_(True)
    opt = torch.optim.AdamW(model_opt + [{"params": list(pl.parameters()), "lr": SB["lr"], "weight_decay": 0.01,
                                         "continued": False}], betas=tuple(cfg["optimizer"]["betas"]), eps=cfg["optimizer"]["eps"])
    for p, state_p in moments.items():
        opt.state[p] = {k: (v.to(DEV) if torch.is_tensor(v) and k != "step" else v.cpu() if torch.is_tensor(v) else v)
                        for k, v in state_p.items()}
    params = [p for g in opt.param_groups for p in g["params"]]"""
    assert old in source
    source = source.replace("    model.gaze_forecast = None\n", "")
    source = source.replace(old,new + "\n    model.gaze_forecast = None")
    source = source.replace('base, micro = ck["state"]["update"], SB["micro_batches_at_64"]',
                            'base, micro = ck["state"]["update"], int(__import__("os").environ.get("PL_PILOT_MICRO", "8"))')
    source = source.replace('grp["lr"] = SB["lr"] * min(1.0, u / SB["warmup"])',
                            'if not grp["continued"]:\n                grp["lr"] = SB["lr"]')
    source = source.replace('if u % 100 == 0 or u == updates:', 'if u % 20 == 0 or u == updates:')
    source = source.replace('"update": u}, RUN / f"plastic_{u}.pt")',
                            '"update": u, "denoiser": {k: v for k,v in den.state_dict().items() if not k.startswith("plastic.")} if JOINT else None}, RUN / f"plastic_{u}.pt")')
    exec(source,scope)
    scope["main"](UPDATES)


def load(arm):
    model,cfg = E.AI.load(E.C5.CK)
    den = model.denoiser
    pl = E.PLS.Plastic(den.W,T.LAYER["heads"],T.LAYER["dk"],T.LAYER["dv"]).to(E.DEV)
    path = E.RUN/"plastic_2000.pt" if arm.startswith("existing") else OUT/arm/f"plastic_{UPDATES}.pt"
    state = torch.load(path,map_location=E.DEV,weights_only=False)
    if state.get("denoiser") is not None:
        den.load_state_dict(state["denoiser"],strict=True)
    pl.load_state_dict(state["plastic"])
    model.requires_grad_(False).eval()
    pl.requires_grad_(False).eval()
    E.PLS.install(den,pl)
    E.EV._MEM["model"]=model
    return model,cfg,pl


def ledgers():
    path = E.RUN/"evaluation_2000_units.json"
    units = [r for r in json.loads(path.read_text()) if r["kind"]=="drink"]
    pairs=defaultdict(dict)
    for u in units:
        pairs[u["e"]][u["rule"]]={v["t"]:v for v in u["events"]}
    result={}
    for e,p in pairs.items():
        both=sorted(set(p["A"]) & set(p["B"]))
        matched=[t for t in both if p["A"][t]["inc"]==1 and p["B"][t]["inc"]==2 and
                 p["A"][t]["earlier"]>=2 and p["B"][t]["earlier"]>=2 and max(p[c][t]["prev"] for c in ("A","B"))<=7]
        if matched:
            take=np.linspace(0,len(matched)-1,min(len(matched),MAX_EVENTS),dtype=int)
            result[e]=[matched[i] for i in take]
        if len(result)==N_EPISODES:
            break
    return result


@torch.no_grad()
def sample_digits(model,cfg,R,st,e,ts,prev,fast_state):
    ctx = model.denoiser._pl
    i=torch.arange(len(ts),device=E.DEV)
    prev=torch.as_tensor(prev,device=E.DEV)
    try:
        if fast_state is None:
            ctx["mode"] = "off"
        else:
            ctx.update(mode="fixed",S=fast_state)
        digits, margins, probabilities = [], [], []
        for k in range(DRAWS):
            p,v=E.C4.samples(model,cfg,st,e,ts,k)
            logits=R["hud"](E.S2.hud_x(p.float(),v.float()).half())["hud"].reshape(len(p),16,10)[:,E.EG.DRINK].float()
            digits.append(logits.argmax(-1)-prev)
            margins.append(logits[i,prev+2]-logits[i,prev+1])
            probabilities.append(logits.softmax(-1)[i,prev+2])
        return [torch.stack(z,1).tolist() for z in (digits,margins,probabilities)]
    finally:
        ctx["mode"] = "off"


def run_panel(arm):
    k0s = ledgers()
    model,cfg,pl=load(arm)
    R=E.S2.load_readers(model,cfg)
    lab=dict(np.load(E.S.LABELS/"s0_dev_labels.npz"))
    eps=E.S.episodes(lab)
    rows=[]
    guard=[]
    for e,query in k0s.items():
        ep=eps[e]
        runs={"A":E.EG.replay(ep.shard,ep.slot),"B":E.EG.replayed("drink",ep)}
        assert all(runs["A"][-1][t-1]==runs["B"][-1][t-1] for t in query)
        histories={}
        for rule,(frames,drink,food,rew,term,acts) in runs.items():
            st=E.FC.episode_state(model,cfg,frames,rew,term,acts,e)
            before,ew,eo,*_=E.write_pass(model,cfg,pl,st,e,max(query),9_100_003*(e+1)+(rule=="B"))
            if rule=="A":
                guard.append({"e":e,"frames":len(ew),"map_with":float(ew[:,:63].mean()),"map_off":float(eo[:,:63].mean()),
                              "hud_with":float(ew[:,63:].mean()),"hud_off":float(eo[:,63:].mean())})
            histories[rule]=(st,{t: before[t] for t in query})
        for rule,(st,_) in histories.items():
            digit=runs[rule][1]
            prev=[int(digit[t-1]) for t in query]
            entries=[{"episode":e,"t":t,"slow_history":rule,"before":pv,"inc":int(digit[t]-pv)}
                     for t,pv in zip(query,prev)]
            for fast in ("A","B","reset","off"):
                S=(torch.cat([histories[fast][1][t] for t in query]) if fast in histories else
                   pl.S0.detach().clone()[None].float().expand(len(query),-1,-1,-1) if fast=="reset" else None)
                digits,margin,prob=sample_digits(model,cfg,R,st,e,query,prev,S)
                for i,entry in enumerate(entries):
                    entry[fast]=digits[i]
                    entry[fast+"_logit_margin"]=margin[i]
                    entry[fast+"_p2"]=prob[i]
            rows.extend(entries)
        print("paired histories",arm,e,"events",len(rows),flush=True)
        (OUT/f"history_{arm}.json").write_text(json.dumps(rows,indent=1)+"\n")
        (OUT/f"guard_{arm}.json").write_text(json.dumps(guard,indent=1)+"\n")
        del histories,runs
        torch.cuda.empty_cache()


if __name__=="__main__":
    {"train":run_training,"read":run_panel}[sys.argv[1]](sys.argv[2])
