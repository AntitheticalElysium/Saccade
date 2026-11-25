"""The denoiser's read compiled (11-25, engineering; no result). This side of the read ranks nothing (it is a smooth
function of the candidates), so compilation can only change float rounding. For one of P1's 64-step micro-batches
(8 streams x 72 frames of real candidates from the memory) and a teacher-sized subset (2 streams), with the read's
output layer randomised so gradients flow: the output and gradients of the eager and the compiled read (relative
differences, against the size of bf16 rounding between two eager tile sizes), and their times.

    MAMBA_DETERMINISTIC=1 LOC_DEVICE=cuda JAX_PLATFORMS=cpu PYTHONPATH=$PWD .venv/bin/python \
        artifacts/experiments/20261125_place_memory/denoiser_read_check.py
"""
import importlib, json, time

import torch

W = importlib.import_module("artifacts.experiments.20261125_place_memory.world")
PL, S2, DEV = W.PL, W.S2, W.DEV


def candidates(parts, n=8, a=300, L=72):
    eps = []
    for r in torch.load(PL.LM.DATA / "tokens_panel.pt")[:n]:
        eps.append({k: (x[:a + L] if torch.is_tensor(x) and len(x) > a + L else x) for k, x in r.items()} | {"T": min(r["T"], a + L - 1)})
    feats = []

    def hook(mem, tt, x, active):
        f, _ = mem.read(tt, x)
        if a <= mem.frame < a + L:
            feats.append(f.half())
    PL.run_lanes(parts, eps, hook=hook)
    return torch.stack(feats, 1)


if __name__ == "__main__":
    torch.manual_seed(0)
    model, cfg = S2.AI.load(S2.P15)
    den = model.denoiser
    W.install(den)
    den.train()
    with torch.no_grad():
        den.mem_out.weight.normal_(0, 0.02)
    pin = candidates(PL.load())
    cell0 = torch.randn(*pin.shape[:2], PL.MAP, den.W, device=DEV, dtype=torch.bfloat16)
    params = [den.mem_kv[0].weight, den.mem_q.weight, den.mem_rel.weight, den.mem_out.weight]

    def train_pass(fn, rows, tile):
        cell = cell0[rows].clone().requires_grad_(True)
        den.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            r = torch.cat([W.checkpoint(fn, cell[:, a:a + tile], pin[rows, a:a + tile], use_reentrant=False)
                           for a in range(0, cell.shape[1], tile)], 1)
        (r.float() * torch.linspace(-1, 1, r.shape[-1], device=DEV)).sum().backward()
        return [r.detach().float(), cell.grad.float()] + [p.grad.float().clone() for p in params]

    def nograd_pass(fn, rows, tile):
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            return torch.cat([fn(cell0[rows, a:a + tile], pin[rows, a:a + tile]) for a in range(0, pin.shape[1], tile)], 1)

    def timed(f, *a, reps=5):
        for _ in range(2):
            f(*a)
        torch.cuda.synchronize(); t0 = time.time()
        for _ in range(reps):
            f(*a)
        torch.cuda.synchronize()
        return 1000 * (time.time() - t0) / reps

    names = ["output", "cell_grad", "kv_weight_grad", "q_weight_grad", "rel_weight_grad", "out_weight_grad"]
    rel = lambda a, b: {k: float((x - y).norm() / y.norm()) for k, x, y in zip(names, a, b)}
    full, sub = list(range(8)), [0, 1]
    eager = den.read_out
    res = {"eager_tile16_vs_tile8": rel(train_pass(eager, full, 16), train_pass(eager, full, 8))}
    for mode in ("static", "dynamic"):
        comp = torch.compile(eager, dynamic=(mode == "dynamic"))
        ref, got = train_pass(eager, full, 16), train_pass(comp, full, 16)
        res[f"compiled_{mode}"] = {"vs_eager": rel(got, ref),
                                   "train_ms": {"eager": timed(train_pass, eager, full, 16), "compiled": timed(train_pass, comp, full, 16)},
                                   "nograd_teacher_ms": {"eager": timed(nograd_pass, eager, sub, 16), "compiled": timed(nograd_pass, comp, sub, 16)}}
        print(mode, json.dumps(res[f"compiled_{mode}"]), flush=True)
    print(json.dumps(res, indent=1))
    (PL.HERE / "denoiser_read_check.json").write_text(json.dumps(res, indent=1) + "\n")
