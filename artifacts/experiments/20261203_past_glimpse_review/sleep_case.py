"""Localize the single dominant HUD event and test additional noise draws."""
import json
from pathlib import Path
import numpy as np
import torch

from . import factorial as F

R,OUT=F.R,Path(__file__).resolve().parent/"run"
E,DEV=F.E,F.DEV


if __name__=="__main__":
    torch.set_num_threads(2)
    model,cfg=R.load(R.OUT/"route/chooser/model_3000.pt",True)
    sub,eps,grids,offsets,length=E.readout_panel(cfg,False)
    episode,site=6,88
    cases,fix=R.probes(grids,episode,length)
    idx=next(i for i,r in enumerate(cases) if r[0]==site and r[2]==1)
    start=(idx//R.BATCH)*R.BATCH
    orig=cases[start:start+R.BATCH]
    data=R.episode(model,cfg,eps,episode,fix,max(r[0] for r in cases)+R.K_AHEAD+2)
    assert cases[idx][1]==42
    intact=F.batch(model,cfg,data,orig)
    raw = dict(case=list(cases[idx]),cells=R.WIN[cases[idx][1]].tolist(),
               source_sleep=[bool(s) for s in sub["s_sleep"][offsets[episode]+site:offsets[episode]+site+3]],
               body=sub["s_body"][offsets[episode]+site:offsets[episode]+site+3].tolist(),
               original=intact["p"][idx-start,:,:63].mean(1).tolist(),
               branches=list(F.ORDER),rows={})
    for name, rows in (("map_row",[0]),("body_row",[1]),("inventory_row",[2]),("all_rows",[0,1,2])):
        visible=torch.zeros((21,21,1),device=DEV,dtype=torch.bool)
        for y in rows:
            visible[7*y:7*(y+1)]=True
        vals=F.batch(model,cfg,data,orig,(visible,idx-start))["p"][idx-start,:,:63].mean(1)
        seed=[]
        for k in range(16):
            ans=F.batch(model,cfg,data,[cases[idx]],(visible,0),seed_offset=120500+k)
            seed.append(ans["p"][0,:,:63].mean(1).tolist())
        raw["rows"][name]=dict(original_draw=vals.tolist(),new_draws=seed)
    (OUT/"sleep_case.json").write_text(json.dumps(raw,indent=2)+"\n")
    print(json.dumps({k:v for k,v in raw.items() if k!="rows"}),flush=True)
    for k,v in raw["rows"].items():
        arr=np.array(v['new_draws'])
        print(k,v["original_draw"],arr.mean(0).tolist(),"sharp improves n",int((arr[:,3]>arr[:,0]).sum()),"/16",flush=True)
