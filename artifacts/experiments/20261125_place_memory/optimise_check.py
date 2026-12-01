"""The optimisation's equivalence and speed check (PLAN, "Optimisation"; engineering, no result). On 16 panel episodes of
400 frames with the sense: the read's features at every 25th frame from (a) the gated version (commit 2d88ecc1), (b) the
refactored eager read_core, (c) the compiled read_core; whether they agree; and ms per batched step of the whole memory
(move, recall, remember) for each.

    MAMBA_DETERMINISTIC=1 LOC_DEVICE=cuda JAX_PLATFORMS=cpu PYTHONPATH=$PWD .venv/bin/python \
        artifacts/experiments/20261125_place_memory/optimise_check.py <path of the gated place.py>
"""
import importlib, importlib.util, json, sys, time

import torch

PL = importlib.import_module("artifacts.experiments.20261125_place_memory.place")
spec = importlib.util.spec_from_file_location("place_gated", sys.argv[1])
OLD = importlib.util.module_from_spec(spec); spec.loader.exec_module(OLD)


def episodes(n=16, frames=400):
    out = []
    for r in torch.load(PL.LM.DATA / "tokens_panel.pt")[:n]:
        T = min(r["T"], frames)
        out.append({k: (x[:T + 1] if torch.is_tensor(x) and len(x) == r["T"] + 1 else x) for k, x in r.items()} | {"T": T})
    return out


def run(mod, parts, eps, keep=True):
    feats = {}

    def hook(mem, tt, x, active):
        f, _ = mem.read(tt, x)
        t = int(tt[0]) if not hasattr(mem, "frame") or mem.frame is None else mem.frame
        if keep and t % 25 == 0:
            feats[t] = (f.clone(), tuple(z.clone() for z in mem.last_read) if mem.last_read is not None else None)
    torch.cuda.synchronize(); t0 = time.time()
    mod.run_lanes(parts, eps, hook=hook)
    torch.cuda.synchronize()
    return feats, 1000 * (time.time() - t0) / (max(e["T"] for e in eps) + 1)


def compare(a, b):
    worst, cand_same, cand_n = 0.0, 0, 0
    for t in a:
        fa, ca = a[t]; fb, cb = b[t]
        worst = max(worst, float((fa - fb).abs().max()))
        if ca is not None:
            same = (ca[0] == cb[0]) & (ca[1] == cb[1]) & (ca[2] == cb[2])
            cand_same += int(same.sum()); cand_n += same.numel()
    return {"max_feature_diff": worst, "candidates_identical_share": cand_same / max(cand_n, 1)}


if __name__ == "__main__":
    eps = episodes()
    parts_old, parts = OLD.load(), PL.load()
    run(OLD, parts_old, eps[:2], keep=False); run(PL, parts, eps[:2], keep=False)      # warm-up
    fo, ms_old = run(OLD, parts_old, eps)
    fe, ms_eager = run(PL, parts, eps)
    PL.READ = torch.compile(PL.read_core, dynamic=False)
    t0 = time.time(); run(PL, parts, eps, keep=False); compile_s = time.time() - t0       # compiles every bucket
    fc, ms_comp = run(PL, parts, eps)
    res = {"ms_per_batched_step": {"gated": ms_old, "refactored_eager": ms_eager, "compiled": ms_comp},
           "first_pass_with_compilation_s": compile_s,
           "refactored_vs_gated": compare(fe, fo), "compiled_vs_eager": compare(fc, fe)}
    print(json.dumps(res, indent=1))
    (PL.HERE / "optimise_check.json").write_text(json.dumps(res, indent=1) + "\n")
