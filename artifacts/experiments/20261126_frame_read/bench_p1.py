"""The PLAN's benchmark (engineering; no result): a full P1 update with and without the frame read, at P1's two shapes, on
P1.5's own checkpoints (ckpt_04 at 64 steps, ckpt_10 at 256), micro-batches (2 and 8) and trainable parameters (the
whole world, the harmoniser's loss, the chooser of the time), as `20261123_step_costs/training_perf.py` times it and as
20261125's bench_p1.py did. The memory arm adds: the chunk's perception without gradient (integration can share P1's own
pass), the belief pre-pass (the frame score's input), the memory phase (frames.ChunkMemory: move, remember, recall for
the 16 streams a chunk at a time), the read and the motion input in the denoiser, their parameters in the optimizer.
Three warm-ups, then `reps` timed updates; medians. Arms run back to back (the laptop GPU drifts with heat).

    MAMBA_DETERMINISTIC=1 LOC_DEVICE=cuda JAX_PLATFORMS=cpu PYTHONPATH=$PWD .venv/bin/python \
        artifacts/experiments/20261126_frame_read/bench_p1.py <steps> <native|memory> [reps]
"""
import importlib, json, sys, tempfile
from time import perf_counter

import numpy as np
import torch

W = importlib.import_module("artifacts.experiments.20261126_frame_read.world")
TP = importlib.import_module("artifacts.experiments.20261123_step_costs.training_perf")
FR, PL, PR, TR, D, M = W.FR, W.PL, W.PR, W.TR, W.D, W.M
DEV = W.DEV
OUT = W.HERE / "bench_p1.json"
WARM = 3


def main(steps, arm, reps):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    saved = torch.load(TP.RUN / ("ckpt_04.pt" if steps == 64 else "ckpt_10.pt"), map_location="cpu", weights_only=False)
    cfg = saved["cfg"]
    streams_cls, TP.D.Streams = TP.D.Streams, PR.PosStreams          # the same draws, with episode index and time
    with tempfile.TemporaryDirectory(prefix="frame-bench-") as scratch:
        try:
            model, opt, stream, ctrl, carry, cache, record, micro = TP.initialize(saved, cfg, scratch, "native", steps)
        finally:
            TP.D.Streams = streams_cls
        den, sb = model.denoiser, None
        if arm == "memory":
            parts = PL.load()
            Bd = W.belief_dim(cfg)
            before = {id(p) for p in model.parameters()}
            W.install(den, parts, Bd)
            new = [p for p in model.parameters() if id(p) not in before]
            opt.add_param_group({"params": new, "lr": cfg["optimizer"]["lr"], "lr_scale": 1.0, "weight_decay": cfg["optimizer"]["weight_decay"]})
            eps = D.load_split(cfg)["train"]
            spos, start = PR.label_positions(eps)
            sb = FR.ChunkMemory(parts, cfg["data"]["streams"], eps, spos, start, Bd)
            gen = torch.Generator(device=DEV)
        prefix = cfg["data"]["context_prefix"]
        rows_all = np.array_split(np.arange(cfg["data"]["streams"]), micro)
        res = []
        for i in range(reps + WARM):
            torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
            t0 = perf_counter()
            chunk = stream.next(steps)
            ctrl.prepare(chunk, stream)
            torch.cuda.synchronize(); t1 = perf_counter()
            update = saved["state"]["update"] + i
            if sb is not None:
                with torch.no_grad(), TR.autocast(DEV, cfg):
                    Pc = model.perception(torch.as_tensor(chunk["frames"], device=DEV), torch.as_tensor(chunk["fixation"], device=DEV))
                torch.cuda.synchronize(); t2 = perf_counter()
                bel = W.beliefs(model, chunk, carry, cache, record, cfg, np.array_split(np.arange(cfg['data']['streams']), W.BELIEF_GROUPS), Pc)
                torch.cuda.synchronize(); t2b = perf_counter()
                gen.manual_seed(update)
                pin, motion = sb.feats(chunk, Pc, bel, den.mem_score, gen)
                del Pc, bel
                torch.cuda.synchronize(); t3 = perf_counter()
            else:
                t2 = t2b = t3 = t1
            boot = TR.bootstrap_rows(cfg, saved["world_seed"], update)
            opt.zero_grad(set_to_none=True)
            for rows in rows_all:
                if sb is not None:
                    den.place_input = W.select(pin, torch.as_tensor(rows, device=DEV))
                    den.motion_input = motion[rows]
                terms, c_new, cache_new, rec_new = TR.p1_losses(model, D.select(chunk, rows), M.carry_rows(carry, rows), cache[rows], None,
                                                                cfg, boot[rows], update, None, record[rows], TR.gaze_rows(ctrl, rows, steps))
                ((model.harmoniser(TR.groups(terms)) + terms["noise"]) / micro).backward()
                M.carry_put(carry, rows, c_new)
                cache[rows], record[rows] = cache_new, rec_new
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["optimizer"]["grad_clip"])
            opt.step()
            torch.cuda.synchronize(); t4 = perf_counter()
            ctrl.learn(int(chunk["valid"][:, prefix:].sum()))
            torch.cuda.synchronize(); t5 = perf_counter()
            if sb is not None:
                den.place_input = den.place_sub = None; den.motion_input = None
                del pin, motion
            if i >= WARM:
                res.append({"total_s": t5 - t0, "gather_and_chooser_s": (t1 - t0) + (t5 - t4), "perception_for_memory_s": t2 - t1,
                            "belief_prepass_s": t2b - t2, "memory_phase_s": t3 - t2b, "world_update_s": t4 - t3,
                            "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2 ** 30,
                            "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2 ** 30})
            print(i, json.dumps(res[-1] if i >= WARM else {"warmup_s": t5 - t0}), flush=True)
        out = {"micro_batches": micro, "updates": res, "median": {k: float(np.median([r[k] for r in res])) for k in res[0]}}
    allr = json.loads(OUT.read_text()) if OUT.exists() else {}
    allr.setdefault(str(steps), {})[arm] = out
    OUT.write_text(json.dumps(allr, indent=1) + "\n")
    print(json.dumps(out["median"]), flush=True)


if __name__ == "__main__":
    steps, arm = int(sys.argv[1]), sys.argv[2]
    reps = int(sys.argv[3]) if len(sys.argv) > 3 else 3
    try:
        main(steps, arm, reps)
    except torch.cuda.OutOfMemoryError as e:
        allr = json.loads(OUT.read_text()) if OUT.exists() else {}
        allr.setdefault(str(steps), {})[arm] = {"status": "out_of_memory", "error": str(e)[:300]}
        OUT.write_text(json.dumps(allr, indent=1) + "\n")
        print("out of memory", str(e)[:300], flush=True)
