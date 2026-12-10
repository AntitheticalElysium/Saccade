"""Full train-400 / dev qualification, real tokens only. No world-model updates."""
import importlib
import json
from pathlib import Path
import numpy as np
import torch

E = importlib.import_module("artifacts.experiments.20261030_fovea_placement.evaluate")
OUT = Path(__file__).resolve().parent
torch.set_num_threads(6)
ck = torch.load(E.BASE, map_location="cpu", weights_only=False, mmap=True)
cfg = ck["cfg"]
model = E.M.M0(cfg).cuda().eval().requires_grad_(False)
model.load_state_dict(ck["model"])
rule = {int(k): tuple(v) for k,v in json.loads((E.HERE / "map.json").read_text())["rule"].items()}
Ltr = dict(np.load(E.ROOT / "artifacts/eda/s0/s0_train400_labels.npz"))
Ldv = dict(np.load(E.ROOT / "artifacts/eda/s0/s0_dev_labels.npz"))
print("Encoding train-400",flush=True)
tr = E.encode_with(model,Ltr,cfg,E.PM.window_of_state(Ltr,rule))
print("Encoding full dev",flush=True)
dv = E.encode_with(model,Ldv,cfg,E.PM.window_of_state(Ldv,rule))
print("Fitting/qualifying readers",flush=True)
rdr,qual = E.readers(tr,Ltr,dv,Ldv,tr,dv)
res = {"qualification":qual,"real_glimpse_projection":{}}
(OUT / "full_readers.json").write_text(json.dumps(res,indent=2)+"\n")
ctx = E.CAT.contexts(Ldv,dv,np.random.default_rng(2031))[0]
for kind in ("wood","drink","sapling"):
    rows = ctx[kind][:1000]
    info = E.row_info(kind,rows,Ldv)
    f,truth = [],[]
    counts = {}
    for (e,t,*_), inf in zip(rows,info):
        cell,name,start,end,actual = inf
        fix = dv[e]["fix"][t]
        win = E.M.window(fix)
        if not (win == cell).any(): continue
        wc = int(fix[0]*9+fix[1])
        rd = rdr["g"].get((name,wc))
        if rd is None or start not in rd["means"] or end not in rd["means"]: continue
        token = dv[e]["g"][t,int((win==cell).float().argmax())]
        value = E.projection(rd["means"],token[None],np.array([start]),np.array([end]))[0]
        if not np.isfinite(value): continue
        f.append(float(value)); truth.append(float(actual))
        counts[wc] = counts.get(wc,0)+1
    err = abs(float(np.mean(f))-float(np.mean(truth))) if f else None
    res["real_glimpse_projection"][kind] = {"rows":len(f),"projection":float(np.mean(f)) if f else None,
        "recorded_rate":float(np.mean(truth)) if f else None,"absolute_error":err,
        "passes_plan_0_05":bool(err is not None and err<=.05),"window_counts":counts}
(OUT / "full_readers.json").write_text(json.dumps(res,indent=2)+"\n")
print(json.dumps(res,indent=2),flush=True)
