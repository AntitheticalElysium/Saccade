"""Exercise real V4 labels and the look-token resume path without training the world."""
from copy import deepcopy
from dataclasses import fields
import json
from pathlib import Path
import shutil
import tempfile
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch

from saccade import data as D, gaze_credit as GC, model as M, predictive_eye as PE, train as TR
from . import train as arm


def make_streams(eps, cfg, snapshot):
    data = cfg["data"]
    stream = D.Streams(eps, data["streams"], data["context_prefix"], arm.FT.WORLD_SEED, D.frame_offsets(eps))
    stream.load_state(deepcopy(snapshot))
    return stream


def main():
    torch.set_num_threads(2)
    began = perf_counter()
    dev = torch.device("cuda")
    cfg = arm.recipe(5000, "look")
    # Condense the fixture only. Its publication is a plumbing test, never a qualification.
    cfg["fixation"]["predictive_eye"].update(bootstrap_sites=16, bootstrap_steps=24, release_after_frames=arm.START_FRAMES)
    arm.install(cfg)
    assert TR.file_sha256(arm.FT.SOURCE) == arm.FT.SOURCE_SHA
    source = torch.load(arm.FT.SOURCE, weights_only=False, map_location="cpu", mmap=True)
    world = M.M0(cfg).to(dev).requires_grad_(False)
    world.load_state_dict(source["model"])
    world.denoiser.checkpoint = cfg["p1"]["activation_checkpointing"]
    split = D.load_split(cfg)
    eps = split["train"]
    streams = make_streams(eps, cfg, source["streams"])
    carry = tuple(type(c)(*(getattr(c,f.name).to(dev) for f in fields(c))) for c in source["carry"])
    cache = source["cache"].to(dev)
    record = {k:v.to(dev) for k,v in source["record"].items()}
    torch.set_rng_state(source["rng"]["cpu"])
    torch.cuda.set_rng_state(source["rng"]["cuda"])
    st = source["state"].copy()
    with tempfile.TemporaryDirectory(prefix="saccade-joint-look-",dir="/dev/shm") as directory:
        base = Path(directory)
        b, resume = base / "first", base / "resumed"
        b.mkdir(); resume.mkdir()
        controller = PE.Controller(world,cfg,b,dev,arm.FT.WORLD_SEED)
        chunks = 0
        while not controller.initialized and chunks < 8:
            chunk = streams.next(arm.FT.STEPS)
            controller.prepare(chunk,streams,carry,cache,record,st["frames"],st["update"])
            boot = TR.bootstrap_rows(cfg,arm.FT.WORLD_SEED,st["update"])
            forecast = cfg["heads"].get("forecast")
            data = cfg["data"]
            windows = (np.random.default_rng([forecast["seed"],arm.FT.WORLD_SEED,st["update"]])
                       .integers(49,size=(data["streams"],arm.FT.STEPS))) if forecast else None
            with torch.no_grad():
                for rows in np.array_split(np.arange(data["streams"]),data["accumulate_at_64"]):
                    out=arm.FT.CE.p1_losses(world,D.select(chunk,rows),M.carry_rows(carry,rows),cache[rows],None,cfg,
                                            boot[rows],st["update"],None if windows is None else windows[rows],
                                            {k:v[rows] for k,v in record.items()},gaze_credit=controller.capture(rows))
                    M.carry_put(carry,rows,out[1]); cache[rows]=out[2]
                    for k,v in out[3].items():
                        record[k][rows]=v
                    del out
            observed=int(chunk["valid"][:,data["context_prefix"]:].sum())
            controller.learn(observed)
            st["frames"]+=observed; st["update"]+=1; chunks+=1
        assert controller.initialized and controller.labelled >= 16
        assert controller.publish(version=controller.version,frames=st["frames"],fraction=.2,
                                  common={"visual_lower":0.,"rare_reward_lower":0.},
                                  outcomes={"fixture":{"lower":0.}})
        snapshot=controller.state()
        assert snapshot["credit_targets"]==GC.CREDIT_TARGETS and "query" in snapshot["published"]
        assert snapshot["optimizer"]["state"] and snapshot["anchor"] is not None
        TR.atomic_checkpoint({"eye":snapshot,"streams":deepcopy(streams.state()),"st":st,
                              "carry":carry,"cache":cache,"record":record},b/"latest.pt")
        payload=torch.load(b/"latest.pt",weights_only=False,map_location=dev)
        # Install the durable marker before opening the copied eye trace, as the trainer does.
        TR.atomic_checkpoint({"eye":payload["eye"]},resume/"latest.pt")
        shutil.copyfile(controller.trace,resume/controller.trace.name)
        shutil.copyfile(controller.log,resume/controller.log.name)
        restored=PE.Controller(world,cfg,resume,dev,arm.FT.WORLD_SEED)
        restored.load_state(payload["eye"])
        other=make_streams(eps,cfg,payload["streams"])
        a=streams.next(arm.FT.STEPS)
        b=other.next(arm.FT.STEPS)
        np.testing.assert_array_equal(a["episode"],b["episode"])
        controller.prepare(a,streams,carry,cache,record,st["frames"],st["update"])
        restored.prepare(b,other,payload["carry"],payload["cache"],payload["record"],st["frames"],st["update"])
        np.testing.assert_array_equal(controller.pending[1]["window"],restored.pending[1]["window"])
        np.testing.assert_allclose(controller.pending[1]["probability"],restored.pending[1]["probability"],atol=1e-6,rtol=0.)
        for name,x in world.state_dict().items():
            torch.testing.assert_close(x.cpu(),source["model"][name],atol=0.,rtol=0.)
        # The actual regraded evaluation must accept the new head, on fresh held-out histories.
        G=arm.GRADER
        with torch.no_grad(), patch.object(G.OLD,"CHUNKS",1):
            acquired=G.acquired(world,restored,split["monitor"],.2)
        indices,_=G.terminal.terminal_sites(split["dev"],2,np.random.default_rng(62125))
        assert len(indices)==2
        roots=[G.terminal.Root("dev",i,t,False) for i,t in indices]
        head=(restored.candidate,restored.mean,restored.std,float(restored.temp))
        with torch.no_grad(), TR.autocast(dev,cfg):
            paired=G.terminal.take_batch(world,cfg,split,roots,head,44136,0,"mixture",device=dev,learned_fraction=.2)
        assert len(paired)==2 and len(paired[0]["delta"])==2
    result=dict(source=arm.START,target=GC.CREDIT_TARGETS,world_weight_updates=0,bootstrap_rows=controller.labelled,
                alternatives=cfg["fixation"]["predictive_eye"]["bootstrap_alternatives"],chunks=chunks,
                resumed_rung=restored.rung,next_chunk_choices=int(len(restored.pending[1])),
                smoke_terminal_pairs=len(paired)*len(roots), smoke_reward_rows=acquired["reward"]["rows"],
                peak_gib=torch.cuda.max_memory_allocated()/2**30,seconds=perf_counter()-began)
    out=arm.HERE / "checks"
    out.mkdir(exist_ok=True)
    (out/"preflight.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2),flush=True)


if __name__=="__main__":
    main()
