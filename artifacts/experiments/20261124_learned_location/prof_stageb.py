"""Cost profiling, 11-25 (engineering; no result). Run from the repository root with PYTHONPATH=$PWD, LOC_DEVICE=cuda.
Stage B's update, decomposed (11-25, engineering; no result): perception, the memory phase (BatchMemory step + read
+ the feature loop), the copy to the CPU, and the denoiser's forward/backward. Then the same fine-tune without the read
installed, so the read's cost inside the denoiser is the difference. Mirrors world.train; 2 warm-up + N timed updates."""
import importlib, json, os, sys, time
import numpy as np, torch

W = importlib.import_module("artifacts.experiments.20261124_learned_location.world")
LOC, S2, TR, D, PR, M = W.LOC, W.S2, W.TR, W.D, W.PR, W.M
DEV = W.DEV
N = int(sys.argv[1]) if len(sys.argv) > 1 else 12
mode = sys.argv[2] if len(sys.argv) > 2 else "read"           # "read" or "noread"
micro_env = int(os.environ.get("STAGEB_MICRO", "4"))
sync = lambda: torch.cuda.synchronize()

parts = LOC.load()
ck = torch.load(S2.P15, map_location=DEV, weights_only=False)
model, cfg = S2.AI.load(S2.P15)
d, P = cfg["data"], cfg["data"]["context_prefix"]
for prm in model.parameters():
    prm.requires_grad_(False)
den = model.denoiser
if mode == "read":
    W.install(den)
params = list(den.parameters())
for prm in params:
    prm.requires_grad_(True)
model.gaze_forecast = None
model.train()
den.checkpoint = cfg["p1"]["activation_checkpointing"]
opt = torch.optim.AdamW(params, lr=1e-4, betas=tuple(cfg["optimizer"]["betas"]), eps=cfg["optimizer"]["eps"], weight_decay=0.01)
split = D.load_split(cfg)
streams = PR.PosStreams(split["train"], d["streams"], P, seed=ck["world_seed"], targets_offsets=D.frame_offsets(split["train"]))
streams.load_state(ck["streams"])
spos, start = PR.label_positions(split["train"])
carry, cache, record = ck["carry"], ck["cache"].to(DEV), ck["record"].to(DEV)
sb = W.StreamBatch(parts, d["streams"], split["train"], spos, start) if mode == "read" else None
base, micro = ck["state"]["update"], micro_env
T = {"perception": 0.0, "memory": 0.0, "to_cpu": 0.0, "world_fwd_bwd": 0.0, "optimizer": 0.0, "total": 0.0}
for u in range(1, N + 3):
    timed = u > 2
    sync(); t0 = time.time()
    chunk = streams.next(64)
    fr = torch.as_tensor(chunk["frames"], device=DEV); fx = torch.as_tensor(chunk["fixation"], device=DEV)
    with torch.no_grad(), TR.autocast(DEV, cfg):
        Pc = model.perception(fr, fx)
    sync(); t1 = time.time()
    if sb is not None:
        f = sb.feats(chunk, Pc)
        sync(); t2 = time.time()
        feats = f.cpu(); torch.cuda.empty_cache()
        sync(); t3 = time.time()
    else:
        t2 = t3 = t1
    boot = TR.bootstrap_rows(cfg, ck["world_seed"], base + u)
    opt.zero_grad(set_to_none=True)
    for rows in np.array_split(np.arange(d["streams"]), micro):
        if sb is not None:
            den.place_input = feats[rows].to(DEV)
        terms, c_new, cache_new, rec_new = TR.p1_losses(model, D.select(chunk, rows), M.carry_rows(carry, rows), cache[rows],
                                                        None, cfg, boot[rows], base + u, None, record[rows], None)
        (terms["g1"] / micro).backward()
        M.carry_put(carry, rows, c_new)
        cache[rows], record[rows] = cache_new, rec_new
    sync(); t4 = time.time()
    torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step()
    sync(); t5 = time.time()
    if timed:
        for k, v in (("perception", t1 - t0), ("memory", t2 - t1), ("to_cpu", t3 - t2), ("world_fwd_bwd", t4 - t3),
                     ("optimizer", t5 - t4), ("total", t5 - t0)):
            T[k] += v
print(json.dumps({"mode": mode, "micro": micro, "updates": N, **{k: round(v / N, 3) for k, v in T.items()},
                  "peak_gib": torch.cuda.max_memory_allocated() / 2 ** 30}))
