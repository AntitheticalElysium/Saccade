"""Measure the scale and time structure of actual native v2 rollout write errors."""
import json
from pathlib import Path

import numpy as np
import torch

from saccade import data as D
from saccade.model import Record
from saccade.train import file_sha256

HERE=Path(__file__).resolve().parent
SOURCE=HERE.parent/"20261204_ap1_pacman_v2/run"
ARCHIVE=SOURCE/"diagnose"


def rms(x,mask=None):
    v=x.square() if not x.is_complex() else x.abs().square()
    if mask is not None: v=v[mask]
    return float(v.mean().sqrt())


@torch.inference_mode()
def main():
    torch.set_num_threads(3)
    ckpt=SOURCE/"world/ckpt_10.pt"
    cfg=torch.load(ckpt,mmap=True,map_location="cpu",weights_only=False)["cfg"]
    rec=Record(cfg)
    split=D.load_split(cfg)["dev"]
    with np.load(ARCHIVE/"rollouts.npz") as tape, np.load(ARCHIVE/"tokens_dev.npz") as truth:
        starts=tape["starts_open"]
        predicted=torch.tensor(tape["open_K4_tokens"][:,:16].astype("float32"))
        offsets=truth["offsets"]
        n=len(starts)
        np.testing.assert_array_equal(D.frame_offsets(split),offsets)
        idx=offsets[starts[:,0],None]+starts[:,1,None]+np.arange(16)[None]
        position=truth["pos"]
        real=torch.tensor(truth["P"][idx].astype("float32"))
        last=position[idx-1]
        now=position[idx]
    assert predicted.shape==real.shape
    actor=torch.zeros(n,16,81,dtype=torch.bool)
    for xy in (last,now):
        has=np.isfinite(xy).all(-1)
        rows,times=np.nonzero(has)
        cxy=(xy[has]//32).astype(int)
        actor[rows,times,cxy[:,0].clip(0,8)+9*cxy[:,1].clip(0,8)]=True
    # Image labels locate the true player's preceding and current cells for measurement only.
    error=predicted-real
    rand=torch.Generator().manual_seed(22757)
    perturb=torch.randn(real.shape,generator=rand)-real
    age=[]; corrs=[]
    for j in range(1,error.shape[1]):
        q,k=error[:,j-1].flatten(1),error[:,j].flatten(1)
        corrs.append((q*k).sum(-1)/(q.norm(dim=-1)*k.norm(dim=-1)).clamp_min(1e-8))
    for k in (1,2,5,10,16):
        j=k-1
        # Differences in the raw S4 states cancel all presample factual history.
        power=rec.b[None]*rec.a[None]**torch.arange(j,-1,-1)[:,None]
        real_r=torch.einsum("btpc,tm->bpcm",error[:,:k].to(torch.complex64),power)
        iid_r=torch.einsum("btpc,tm->bpcm",perturb[:,:k].to(torch.complex64),power)
        m=actor[:,j]
        age.append(dict(frame=k,input_all_rms=rms(error[:,j]),input_actor_rms=rms(error[:,j],m),
                        input_other_rms=rms(error[:,j],~m),
                        input_cap_1_16_rms=rms(perturb[:,j])/16,input_cap_1_8_rms=rms(perturb[:,j])/8,
                        record_actual_rms=rms(real_r),record_cap_1_16_rms=rms(iid_r)/16,record_cap_1_8_rms=rms(iid_r)/8))
    q=torch.stack(corrs,1)
    result={"starts":n,"source":"native v2 open_K4, same-game recorded commands, factual targets at start+t",
            "world_sha256":file_sha256(ckpt),"age":age,
            "adjacent_error_cosine_median_by_step":q.median(0).values.tolist()}
    (HERE/"rollout_write_errors.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2),flush=True)


if __name__=="__main__":
    main()
