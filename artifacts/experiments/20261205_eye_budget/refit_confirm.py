"""Compare the three refit seeds on the same held-out acquired histories."""
import json

import numpy as np
import torch

from .live_steps import L, OUT, S, V


def main():
    torch.set_num_threads(2)
    declared=("consolidated","consolidated_kl")
    val=json.loads((OUT/"refit_val.json").read_text())
    means={k:np.mean([v for n,v in val.items() if n.rsplit("_",1)[0]==k],0) for k in declared}
    pass_both=[k for k,z in means.items() if (z>=0).all()]
    method=max(pass_both or declared,key=lambda k:means[k][1])
    paths=sorted(k for k in val if k.rsplit("_",1)[0]==method)
    (OUT/"refit_selection.json").write_text(json.dumps(dict(method=method,qualifying=pass_both,
                                                            means={k:z.tolist() for k,z in means.items()}),indent=2)+"\n")
    model,cfg,teacher=V.load_world("mature")
    heads=[L.load_head(L.B.OUT/"head_120501.pt"),L.load_head(L.OUT/"head_49_49_120501.pt")]
    heads.extend(L.load_head(OUT/f"live_{key}.pt") for key in paths)
    names=["original","bootstrap",*paths]
    if (OUT/"calibration.json").exists() and json.loads((OUT/"calibration.json").read_text())["selected"] is not None:
        heads.append(L.load_head(OUT/"calibrated.pt"))
        names.append("calibrated")
    panels=list(S.holdout(cfg))
    S.OUT=OUT
    S.evaluate(model,cfg,teacher,heads,names,panels=lambda _:panels,stem="refit_closed")
    final={}
    for kind in ("natural","event"):
        with np.load(OUT/f"refit_closed_{kind}_rows.npz") as r:
            if kind=="event":
                values=-r["reward_nll"][:,24,:]
            else:
                z=r["visual"]
                values=np.nanmean(np.moveaxis(z,2,1).reshape(len(z),len(heads),-1),axis=-1)
        diff=values[:,2:2+len(paths)].mean(1)-values[:,0]
        rng=np.random.default_rng(122254).integers(len(diff),size=(4096,len(diff)))
        final[kind]=[float(diff.mean()),*np.quantile(diff[rng].mean(1),[.025,.975]).tolist()]
    (OUT/"refit_pooled.json").write_text(json.dumps(final,indent=2)+"\n")
    print(final,flush=True)


if __name__=="__main__":
    main()
