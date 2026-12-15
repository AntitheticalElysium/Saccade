"""Measure the old and expanded auxiliary targets on the same training event indices."""
import json

import numpy as np
import torch

from .localize import CV, D, EXP, HERE, S, TR


def summarize(x):
    ok=np.isfinite(x)
    v=x[ok].astype(np.float64)
    return {"valid":int(ok.sum()),"mean":float(v.mean()),"above_half":float((v>.5).mean())}


def main():
    ck=torch.load(EXP/"20261109_p1_hud_change/run/ckpt_10.pt",mmap=True,map_location="cpu",weights_only=False)
    eps=D.load_split(ck["cfg"])["train"]
    with np.load(S.LABELS/"s0_train_labels.npz") as l:
        full_offsets=np.r_[0,np.cumsum(l["ep_T"]+1)]
        act_offsets=np.r_[0,np.cumsum(l["ep_T"])]
        lookup={(sh,sl):i for i,(sh,sl) in enumerate(zip(l["ep_shard"],l["ep_slot"]))}
        inds=[lookup[x.shard,x.slot] for x in eps]
        ids=np.concatenate([np.arange(full_offsets[i],full_offsets[i+1]) for i in inds])
        y={k:l[k][ids] for k in ("s_inv","s_dir","s_sleep","s_view")}
        a=l["t_action"]
        act=np.concatenate([np.r_[-1,a[act_offsets[i]:act_offsets[i+1]]] for i in inds])
    old_path=D.ROOT/"artifacts/saccade_m0/targets/change_targets.npy"
    new_path=D.ROOT/"artifacts/saccade_full_frame_change/targets/change_targets.npy"
    f4=torch.load(EXP/"20261106_p1f4/run/ckpt_10.pt",mmap=True,map_location="cpu",weights_only=False)
    fingerprints={}
    for arm,path,state in (("f4",old_path,f4),("hud",new_path,ck)):
        fingerprints[arm]=TR.file_sha256(path)
        assert fingerprints[arm]==state["provenance"]["targets_sha256"]
    old=np.load(old_path,mmap_mode="r")
    new=np.load(new_path,mmap_mode="r")
    assert len(old)==len(new)==len(ids)
    prev=np.arange(len(ids))-1
    prev[0]=0
    delta=CV.IF.DIRS[y["s_dir"][prev]]
    row0,col0=3+delta[:,0],4+delta[:,1]
    faced=y["s_view"][prev,row0,col0]
    real=y["s_inv"]
    output={"source_sha256":fingerprints}
    for item,n in (("coal",1),("iron",1),("stone",2),("stone",1),("wood",0)):
        b,_,slot,tool=CV.MINING[item]
        old_count=real[prev,CV.HUD[slot][1]]
        new_count=real[:,CV.HUD[slot][1]]
        base=(faced==b)&(old_count==n)&~y["s_sleep"][prev]
        if tool is not None:
            base &= real[prev,tool]>0
        good=base & (act==CV.DO) & (new_count==n+1)
        quiet=base & (act==0) & (new_count==n)
        table={}
        for tag,m in (("increment",good),("wait",quiet)):
            t=np.flatnonzero(m)
            y0,x0=row0[t],col0[t]
            new_rows=new[t]
            num_new=np.isfinite(new_rows).sum((1,2,3))
            num_old=np.isfinite(old[t]).sum((1,2))
            src,new_face=old[t,y0,x0],new[t,y0,x0]
            table[tag]={"rows":len(t),"valid_targets_per_frame":[float(num_old.mean()),float(num_new.mean())],
                      "old_faced":summarize(src),"new_faced_identity":summarize(new_face[:,0]),
                      "new_faced_shift":summarize(new_face[:,1]),
                      "new_digit_identity":summarize(new[t,slot//9,slot%9,0]),
                      "new_digit_shift":summarize(new[t,slot//9,slot%9,1]),
                      "old_faced_label_mass_per_valid":float(np.nanmean(src/num_old)),
                      "new_faced_label_mass_per_valid":float(np.mean(np.nansum(new_face,axis=1)/num_new))}
        output[f"{item}_{n}"]=table
        print(item,n,table,flush=True)
    (HERE/"TARGETS.json").write_text(json.dumps(output,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
