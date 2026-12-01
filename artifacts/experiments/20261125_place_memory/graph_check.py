"""The optimisation's CUDA-graph check (11-25, engineering; no result). On 16 panel episodes of 400 frames with the
sense: the read replayed as a CUDA graph per bucket against the eager read, at every 10th frame (features and all
candidates, bitwise), and ms per batched step of the whole memory (move, recall, remember) for each.

    MAMBA_DETERMINISTIC=1 LOC_DEVICE=cuda JAX_PLATFORMS=cpu PYTHONPATH=$PWD .venv/bin/python \
        artifacts/experiments/20261125_place_memory/graph_check.py
"""
import importlib, json, time

import torch

PL = importlib.import_module("artifacts.experiments.20261125_place_memory.place")
EAGER = PL.PlaceMemory


class Graphed(EAGER):
    def __init__(self, parts, B, C):
        super().__init__(parts, B, C, graphs=True)


def episodes(n=16, frames=400):
    out = []
    for r in torch.load(PL.LM.DATA / "tokens_panel.pt")[:n]:
        T = min(r["T"], frames)
        out.append({k: (x[:T + 1] if torch.is_tensor(x) and len(x) == r["T"] + 1 else x) for k, x in r.items()} | {"T": T})
    return out


def run(cls, parts, eps, keep=True):
    rec = {}

    def hook(mem, tt, x, active):
        f, _ = mem.read(tt, x)
        if keep and mem.frame % 10 == 0:
            rec[mem.frame] = (f.cpu(), tuple(z.cpu() for z in mem.last_read) if mem.last_read is not None else None)
    PL.PlaceMemory = cls
    try:
        torch.cuda.synchronize(); t0 = time.time()
        PL.run_lanes(parts, eps, hook=hook)
        torch.cuda.synchronize()
    finally:
        PL.PlaceMemory = EAGER
    return rec, 1000 * (time.time() - t0) / (max(e["T"] for e in eps) + 1)


if __name__ == "__main__":
    eps = episodes()
    parts = PL.load()
    run(EAGER, parts, eps[:2], keep=False); run(Graphed, parts, eps[:2], keep=False)      # warm-up (and captures)
    ref, ms_eager = run(EAGER, parts, eps)
    t0 = time.time(); run(Graphed, parts, eps, keep=False); first = time.time() - t0      # a fresh memory captures again
    got, ms_graph = run(Graphed, parts, eps)
    same_f = all(torch.equal(ref[t][0], got[t][0]) for t in ref)
    same_c = all((ref[t][1] is None and got[t][1] is None) or all(torch.equal(a, b) for a, b in zip(ref[t][1], got[t][1])) for t in ref)
    res = {"frames_compared": len(ref), "features_bitwise_identical": same_f, "candidates_bitwise_identical": same_c,
           "ms_per_batched_step": {"eager": ms_eager, "graphs": ms_graph}, "first_pass_with_capture_s": first}
    print(json.dumps(res, indent=1))
    (PL.HERE / "graph_check.json").write_text(json.dumps(res, indent=1) + "\n")
