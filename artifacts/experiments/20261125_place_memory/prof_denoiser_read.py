"""The denoiser's read alone (11-25, engineering; no result): forward + backward of the read's contribution for one of
P1's 64-step micro-batches (8 streams x 72 frames), on realistic features from the memory phase, per tile size; and
the no-gradient forward the shortcut's teacher passes make. Times and peak memory; then eager against compiled (the
read's output layer is still zero here, so its relative differences are undefined: denoiser_read_check.py does that)."""
import importlib, json, time

import torch
from torch.profiler import profile, ProfilerActivity

W = importlib.import_module("artifacts.experiments.20261125_place_memory.world")
PL, S2, DEV = W.PL, W.S2, W.DEV

if __name__ == "__main__":
    model, cfg = S2.AI.load(S2.P15)
    den = model.denoiser
    W.install(den)
    den.train()
    eps = [r for r in torch.load(PL.LM.DATA / "tokens_panel.pt")[:8]]
    feats = []
    parts = PL.load()

    def hook(mem, tt, x, active):
        f, _ = mem.read(tt, x)
        if 300 <= int(tt[0]) < 372:
            feats.append(f.half())
    for e in eps:
        e["T"] = min(e["T"], 371)
    PL.run_lanes(parts, [{k: (x[:372] if torch.is_tensor(x) and len(x) > 372 else x) for k, x in e.items()} for e in eps], hook=hook)
    pin = torch.stack(feats, 1)                                         # [8, 72, 63, 25, FEAT]
    cell = torch.randn(8, 72, PL.MAP, den.W, device=DEV, dtype=torch.bfloat16, requires_grad=True)
    den.place_input = pin
    out = {"pin_MiB": pin.numel() * 2 / 2 ** 20}

    def body(tile, grad=True):
        W.TILE = tile
        outs = []
        for a in range(0, 72, tile):
            c_, p_ = cell[:, a:a + tile], pin[:, a:a + tile]
            outs.append(W.checkpoint(fn, c_, p_, use_reentrant=False) if grad else fn(c_, p_))
        return torch.cat(outs, 1)

    fn = den.read_out
    for tile in (8, 16, 36, 72):
        try:
            for rep in range(3):
                torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); base = torch.cuda.memory_allocated()
                t0 = time.time()
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    r = body(tile)
                r.float().square().mean().backward()
                torch.cuda.synchronize(); t1 = time.time()
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    body(tile, grad=False)
                torch.cuda.synchronize(); t2 = time.time()
            out[f"tile_{tile}"] = {"train_fwd_bwd_ms": 1000 * (t1 - t0), "nograd_fwd_ms": 1000 * (t2 - t1),
                                   "peak_extra_MiB": (torch.cuda.max_memory_allocated() - base) / 2 ** 20}
        except torch.cuda.OutOfMemoryError:
            out[f"tile_{tile}"] = "out_of_memory"
        cell.grad = None; torch.cuda.empty_cache()
        print(tile, out[f"tile_{tile}"], flush=True)
    # compiled read_out (no ranking on this side, so only float-level differences are expected)
    eager = fn
    ref = {}
    for name, f_ in (("eager", eager), ("compiled", torch.compile(eager, dynamic=False))):
        fn = f_
        for rep in range(4):
            cell.grad = None
            torch.cuda.synchronize(); t0 = time.time()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                r = body(16)
            r.float().square().mean().backward()
            torch.cuda.synchronize(); t1 = time.time()
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                body(16, grad=False)
            torch.cuda.synchronize(); t2 = time.time()
        g = {"out": r.detach().float(), "cell": cell.grad.float().clone(), "kv": den.mem_kv[0].weight.grad.float().clone()}
        den.zero_grad(set_to_none=True)
        out[name] = {"train_fwd_bwd_ms": 1000 * (t1 - t0), "nograd_fwd_ms": 1000 * (t2 - t1)}
        ref[name] = g
    out["compiled_vs_eager_rel"] = {k: float((ref["compiled"][k] - ref["eager"][k]).norm() / ref["eager"][k].norm()) for k in ref["eager"]}
    print(json.dumps(out, indent=0))
    (PL.HERE / "prof_denoiser_read.json").write_text(json.dumps(out, indent=1) + "\n")
