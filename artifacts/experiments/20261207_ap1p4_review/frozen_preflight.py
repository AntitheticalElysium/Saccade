"""Fit the arm's real bootstrap eye on frozen v4, then run its unforced release judge."""
import importlib
import json
from dataclasses import fields
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from saccade import data as D, model as M, predictive_eye as PE, train as TR

FT = importlib.import_module("artifacts.experiments.20261207_ap1p4_finetune.train")
CE = FT.CE
HERE = Path(__file__).resolve().parent


def main():
    t0 = perf_counter()
    cfg = FT.check_recipe(FT.recipe())
    CE.install(FT.SOURCES, cfg["record"]["denoiser_noise"])
    device = torch.device("cuda")
    ck = torch.load(FT.SOURCE, map_location="cpu", weights_only=False, mmap=True)
    world = M.M0(cfg).to(device).requires_grad_(False)
    world.load_state_dict(ck["model"])
    world.denoiser.checkpoint = cfg["p1"]["activation_checkpointing"]
    split = D.load_split(cfg)
    episodes = split["train"]
    d, prefix = cfg["data"], cfg["data"]["context_prefix"]
    streams = D.Streams(episodes, d["streams"], prefix, FT.WORLD_SEED, D.frame_offsets(episodes))
    streams.load_state(ck["streams"])
    carry = tuple(type(c)(*(getattr(c, f.name).to(device) for f in fields(c))) for c in ck["carry"])
    cache = ck["cache"].to(device)
    record = {k: v.to(device) for k, v in ck["record"].items()}
    st = ck["state"].copy()
    controller = PE.Controller(world, cfg, HERE / "run" / "shadow", device, FT.WORLD_SEED)
    torch.set_rng_state(ck["rng"]["cpu"])
    torch.cuda.set_rng_state(ck["rng"]["cuda"])
    del ck
    while not controller.initialized:
        chunk = streams.next(FT.STEPS)
        controller.prepare(chunk, streams, carry, cache, record, st["frames"], st["update"])
        boot = TR.bootstrap_rows(cfg, FT.WORLD_SEED, st["update"])
        fw = np.random.default_rng([cfg["heads"]["forecast"]["seed"], FT.WORLD_SEED, st["update"]]).integers(49, size=(d["streams"], FT.STEPS)) if cfg["heads"].get("forecast") else None
        with torch.no_grad():
            for rows in np.array_split(np.arange(d["streams"]), d["accumulate_at_64"]):
                out = CE.p1_losses(world, D.select(chunk, rows), M.carry_rows(carry, rows), cache[rows], None, cfg,
                                   boot[rows], st["update"], None if fw is None else fw[rows],
                                   {k: v[rows] for k, v in record.items()}, gaze_credit=controller.capture(rows))
                M.carry_put(carry, rows, out[1])
                cache[rows] = out[2]
                for k, value in out[3].items():
                    record[k][rows] = value
                del out
        observed = int(chunk["valid"][:, prefix:].sum())
        controller.learn(observed)
        st["frames"] += observed
        st["update"] += 1
        if st["update"] % 25 == 0 or controller.initialized:
            print("shadow", st["update"], controller.labelled, round(perf_counter() - t0, 2), flush=True)
    results = {
        "source_sha256": TR.file_sha256(FT.SOURCE),
        "fit_state": st, "labels": controller.labelled, "fit_seconds": perf_counter() - t0,
    }
    target = HERE / "run" / "shadow"
    bounds = CE.evaluate(world, controller, split["monitor"])
    results["unforced_gate"] = controller.publish(version=controller.version, frames=st["frames"], **bounds)
    results["bounds"] = bounds
    results["peak_allocated_gib"] = torch.cuda.max_memory_allocated() / 2 ** 30
    torch.save(controller.state(), target / "head.pt")
    (target / "preflight.json").write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    main()
