"""One same-budget world from initialization with uncertainty shared at the newest write."""
import argparse
import copy
import json
from pathlib import Path

import torch

from saccade import train as TR

HERE=Path(__file__).resolve().parent
REFERENCE=HERE.parent/"20261204_ap1_pacman_v2/run/world/ckpt_10.pt"
OUT=HERE/"run"/"coupled_scratch"
PERSISTENT_OUT=OUT.with_name("persistent_scratch")


def setup(persistent=False):
    source=torch.load(REFERENCE,map_location="cpu",weights_only=False)
    cfg=copy.deepcopy(source["cfg"])
    assert cfg["data"]["corpus"]=="artifacts/pacman_v2" and cfg.get("memory") is None
    assert cfg["data"]["context_prefix"]==8 and not cfg.get("fixation",{}).get("predictive_eye")
    mode="denoiser_persistent_context" if persistent else "denoiser_latest_context"
    cfg["record"][mode]=True
    output=PERSISTENT_OUT if persistent else OUT
    cfg["p1"]["out_dir"]=str(output.relative_to(TR.ROOT))
    first_half=cfg["p1"]["frames"]//2//(cfg["data"]["streams"]*cfg["data"]["chunk_steps"][0])
    return cfg,source["world_seed"],first_half


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--smoke",action="store_true")
    p.add_argument("--describe",action="store_true")
    p.add_argument("--full",action="store_true")
    p.add_argument("--persistent",action="store_true")
    args=p.parse_args()
    torch.set_num_threads(2)
    cfg,seed,midpoint=setup(args.persistent)
    output=PERSISTENT_OUT if args.persistent else OUT
    print(json.dumps(dict(world_seed=seed,first_half_updates=midpoint,full_budget=cfg["p1"]["frames"],
                          source=str(REFERENCE),target=str(output),recipe=cfg["record"])),flush=True)
    if not args.describe:
        if args.smoke:
            path=output.with_name(output.name+"_smoke")
            if args.persistent:
                cfg["p1"].update(frames=4096,checkpoint_every_fraction=.5)
                cfg["p1"]["monitor"]["windows"]=6
                cfg["edm"]["shortcut"]["bootstrap_start"]=0
                TR.p1(cfg,seed,path,updates=2,log_every=1)
                TR.p1(cfg,seed,path,updates=3,log_every=1)
                ck=torch.load(path/"latest.pt",map_location="cpu",weights_only=False)
                assert ck["state"]["update"]==3 and ck["state"]["frames"]==6144
                assert all(torch.isfinite(v).all() for v in ck["record"].values())
                assert set(ck["record"])=={"raw","noisy","periphery","glimpse","lighting"}
                assert not torch.equal(ck["record"]["raw"],ck["record"]["noisy"])
                print("persistent resume and phase switch passed",ck["state"],flush=True)
            else:
                model=TR.p1(cfg,seed,path,updates=4,checkpoints=False,log_every=1)
                split=TR.D.load_split(cfg)
                print("smoke monitor",json.dumps(TR.monitor(model,cfg,split["monitor"],n_windows=8)),flush=True)
        else:
            TR.p1(cfg,seed,output,updates=None if args.full else midpoint)


if __name__=="__main__":
    main()
