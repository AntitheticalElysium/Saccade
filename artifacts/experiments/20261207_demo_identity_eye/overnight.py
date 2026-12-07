"""Read-only checkpoint comparison and a frozen joint-eye compatibility smoke."""
import argparse
from dataclasses import fields
import importlib
import json
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch

from saccade import data as D, gaze_credit as GC, model as M, predictive_eye as PE, train as TR
from .gaze_policy import EXPS, RUN

FT=importlib.import_module("artifacts.experiments.20261207_ap1p4_finetune.train")
JOINT=importlib.import_module("artifacts.experiments.20261207_eye_outcome_credit.teacher")
REVIEW=EXPS/"20261207_ap1p4_review/run/shadow"


def chronology():
    folder=FT.HERE/"run/regraded"
    out={}
    for label,path in (("v4_ckpt_10",FT.SOURCE),("global_10313",folder/"ckpt_30.pt"),("stopped_4000",folder/"ckpt_33.pt")):
        ck=torch.load(path,map_location="cpu",mmap=True,weights_only=False)
        out[label]=dict(path=str(path),update=ck["state"]["update"],frames=ck["state"]["frames"],
                        credit_targets=(ck["fixation_controller"] or {}).get("credit_targets"))
    old=torch.load(REVIEW/"head.pt",map_location="cpu",weights_only=True)
    out["old_frozen_head"]=dict(sites=old["labelled"],targets=old.get("credit_targets"),canonical_targets=GC.CREDIT_TARGETS,
                                  reusable_credit=old.get("credit_targets")==GC.CREDIT_TARGETS)
    log=[json.loads(row) for row in (folder/"log.jsonl").read_text().splitlines()]
    out["monitor"]=dict((r["update"],r["monitor"]["g1"]) for r in log if r.get("monitor") and r.get("update"))
    out["last_wall_seconds_per_update"]=( (folder/"ckpt_33.pt").stat().st_mtime-(folder/"ckpt_30.pt").stat().st_mtime )/1500
    return out


@torch.no_grad()
def smoke():
    t0=perf_counter()
    cfg=FT.check_recipe(FT.recipe())
    cfg["fixation"]["predictive_eye"].update(bootstrap_sites=16,bootstrap_steps=24)
    FT.CE.install(FT.SOURCES,cfg["record"]["denoiser_noise"])
    device=torch.device("cuda")
    ck=torch.load(FT.SOURCE,map_location="cpu",mmap=True,weights_only=False)
    world=M.M0(cfg).to(device).requires_grad_(False)
    world.load_state_dict(ck["model"])
    world.denoiser.checkpoint=cfg["p1"]["activation_checkpointing"]
    eps=D.load_split(cfg)["train"]
    data=cfg["data"]; prefix=data["context_prefix"]
    streams=D.Streams(eps,data["streams"],prefix,FT.WORLD_SEED,D.frame_offsets(eps))
    streams.load_state(ck["streams"])
    carry=tuple(type(c)(*(getattr(c,f.name).to(device) for f in fields(c))) for c in ck["carry"])
    cache=ck["cache"].to(device)
    record={k:v.to(device) for k,v in ck["record"].items()}
    st=ck["state"].copy()
    target=RUN/"bootstrap-smoke"
    target.mkdir(exist_ok=True)
    controller=PE.Controller(world,cfg,target,device,FT.WORLD_SEED)
    torch.set_rng_state(ck["rng"]["cpu"]); torch.cuda.set_rng_state(ck["rng"]["cuda"])
    del ck
    completed=0
    with patch.object(PE,"select_sites",JOINT.sites):
        while not controller.initialized and completed<8:
            chunk=streams.next(FT.STEPS)
            controller.prepare(chunk,streams,carry,cache,record,st["frames"],st["update"])
            boot=TR.bootstrap_rows(cfg,FT.WORLD_SEED,st["update"])
            f=cfg["heads"].get("forecast")
            fw=np.random.default_rng([f["seed"],FT.WORLD_SEED,st["update"]]).integers(49,size=(data["streams"],FT.STEPS)) if f else None
            for rows in np.array_split(np.arange(data["streams"]),data["accumulate_at_64"]):
                out=FT.CE.p1_losses(world,D.select(chunk,rows),M.carry_rows(carry,rows),cache[rows],None,cfg,
                                    boot[rows],st["update"],None if fw is None else fw[rows],
                                    {k:v[rows] for k,v in record.items()},gaze_credit=controller.capture(rows))
                M.carry_put(carry,rows,out[1]); cache[rows]=out[2]
                for k,v in out[3].items():
                    record[k][rows]=v
            observed=int(chunk["valid"][:,prefix:].sum())
            with torch.enable_grad():
                controller.learn(observed)
            completed+=1; st["update"]+=1; st["frames"]+=observed
    assert controller.initialized and controller.state()["credit_targets"]==GC.CREDIT_TARGETS
    return dict(kind="16-site frozen bootstrap smoke",world_updates=0,labels=controller.labelled,
                alternatives=cfg["fixation"]["predictive_eye"]["bootstrap_alternatives"],read_chunks=completed,
                seconds=perf_counter()-t0,peak_gib=torch.cuda.max_memory_allocated()/2**30,targets=GC.CREDIT_TARGETS)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--smoke",action="store_true")
    args=p.parse_args(); torch.set_num_threads(2)
    result=chronology()
    (RUN/"overnight-check.json").write_text(json.dumps(result,indent=2)+"\n")
    if args.smoke:
        result["frozen_smoke"]=smoke()
        (RUN/"overnight-check.json").write_text(json.dumps(result,indent=2)+"\n")
    print(result,flush=True)


if __name__=="__main__":
    main()
