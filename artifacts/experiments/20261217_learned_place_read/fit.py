"""Train the two retrieval coefficients on AP1 world 1 (ckpt_10) by the world's own loss, everything else frozen.

    python -m artifacts.experiments.20261217_learned_place_read.fit parity     # checks, no learning
    python -m artifacts.experiments.20261217_learned_place_read.fit fit N      # N updates

The training stream continues from checkpoint 10's saved state (streams, Mamba carry, record, place stores), as the
run itself would have. Only G1 reads the place memory, so G1 is the objective; its gradient reaches the coefficients
through the blend (readscore.py). Looks: the streams' own uniform draws (the eye is not run; it does not change which
views a place has, only the glimpse values stored with them).
"""

import os

os.environ.setdefault("MAMBA_DETERMINISTIC", "1")
os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from saccade import data as D, model as M, train as T

from . import readscore as R

HERE = Path(__file__).resolve().parent
RUN = HERE / "run"
CKPT = T.ROOT / "artifacts/saccade_ap1/p1_world1/ckpt_10.pt"
ROUTE, CHUNK, STREAM = M.PlaceMemory.route, M.PlaceMemory.chunk, M.PlaceStream.read   # canonical


def canonical():
    M.PlaceMemory.route, M.PlaceMemory.chunk, M.PlaceStream.read = ROUTE, CHUNK, STREAM


def load(dev):
    ck = torch.load(CKPT, weights_only=False, map_location=dev)
    cfg, seed = ck["cfg"], ck["world_seed"]
    split = D.load_split(cfg)
    d, P = cfg["data"], cfg["data"]["context_prefix"]
    streams = D.Streams(split["train"], d["streams"], P, seed=seed, targets_offsets=D.frame_offsets(split["train"]),
                        sensor=cfg["memory"]["sensor"])
    model = M.M0(cfg).to(dev)
    model.denoiser.checkpoint = cfg["p1"]["activation_checkpointing"]
    T.set_reward_values(model, split["train"])
    T.set_location(model, cfg)
    model.load_state_dict(ck["model"])
    streams.load_state(ck["streams"])
    for p in model.parameters():
        p.requires_grad_(False)
    state = dict(carry=ck["carry"], cache=ck["cache"], record=ck["record"], place=ck["place"], update=ck["state"]["update"])
    return model, cfg, seed, streams, state


def rows_of(x, rows):
    if x is None:
        return None
    if isinstance(x, dict):
        return {k: v[rows] for k, v in x.items()}
    return x[rows]


def step(model, cfg, seed, chunk, st, rows, S):
    """One microbatch's losses, as p1() computes them (no eye credit, uniform looks)."""
    fw = None
    if cfg["heads"].get("forecast"):
        fw = np.random.default_rng([cfg["heads"]["forecast"]["seed"], seed, st["update"]]).integers(
            49, size=(cfg["data"]["streams"], S))
    boot = T.bootstrap_rows(cfg, seed, st["update"])
    return T.p1_losses(model, D.select(chunk, rows), M.carry_rows(st["carry"], rows), st["cache"][rows], None, cfg,
                       boot[rows], st["update"], None if fw is None else fw[rows], rows_of(st["record"], rows), None,
                       rows_of(st["place"], rows))


def advance(st, rows, out):
    M.carry_put(st["carry"], rows, out[1])
    st["cache"][rows] = out[2]
    if isinstance(st["record"], dict):
        for k, v in out[3].items():
            st["record"][k][rows] = v
    elif st["record"] is not None:
        st["record"][rows] = out[3]
    M.place_put(st["place"], rows, out[-1])


def micro_rows(cfg, S):
    d = cfg["data"]
    micro = d["accumulate_at_64"] if S == d["chunk_steps"][0] else d["accumulate_at_256"]
    return np.array_split(np.arange(d["streams"]), micro)


def parity(dev):
    """On one chunk from checkpoint 10's carried state: the aligned cells are the canonical ones; with the score
    reduced to the location score alone (a steep first coefficient) the reads equal canonical's; G1 has a gradient in
    both coefficients; and the candidate counts and the cost."""
    model, cfg, seed, streams, st = load(dev)
    S = cfg["data"]["chunk_steps"][0]
    chunk = streams.next(S)
    rows = micro_rows(cfg, S)[0]
    t = T.tensors(D.select(chunk, rows), dev)
    place = rows_of(st["place"], rows)
    mem = model.denoiser.place
    P = cfg["data"]["context_prefix"]
    run_args = (t["position"], t["ts"], t["fixation"], t["episode"], t["valid"], P)
    res = {}
    torch.cuda.synchronize(); t0 = time.time()
    seen = torch.cat([place["seen"], torch.cat([t["episode"][..., None], t["ts"][..., None], t["position"]], -1)[:, P:]
                      .masked_fill(~t["valid"][:, P:, None], -1)], 1)
    sup0, a0 = ROUTE(mem, seen, t["episode"], t["ts"], t["position"], t["valid"])
    torch.cuda.synchronize(); res["route_canonical_s"] = time.time() - t0
    R.install(model, (1e7, 0.0))
    torch.cuda.synchronize(); t0 = time.time()
    sup1, a1 = M.PlaceMemory.route(mem, seen, t["episode"], t["ts"], t["position"], t["valid"])
    torch.cuda.synchronize(); res["route_candidates_s"] = time.time() - t0
    res["supported_equal"] = bool(torch.equal(sup0, sup1))
    c0 = set(map(tuple, torch.stack([a0.lane, a0.time, a0.dst], 1).tolist()))
    c1 = set(map(tuple, torch.stack([a1.s_lane, a1.s_time, a1.s_dst], 1).tolist()))
    res["aligned_cells_equal"] = c0 == c1
    res["aligned_cells"] = len(c0)
    res["candidate_rows"] = len(a1.seg)
    counts = torch.bincount(a1.seg)
    res["candidates_per_cell"] = {"mean": float(counts.float().mean()), "median": float(counts.median()),
                                  "max": int(counts.max()), "share_with_more_than_one": float((counts > 1).float().mean())}
    res["donor_groups"] = {"canonical": int(a0.group.max()) + 1, "candidates": int(a1.group.max()) + 1}
    # reads at the writing layer of store 0: canonical vs steep location-only blend
    outs = {}
    x = torch.randn(len(rows), t["valid"].shape[1], M.NT, cfg["denoiser"]["width"], device=dev,
                    generator=torch.Generator(device=dev).manual_seed(0))
    for name, install in (("canonical", canonical), ("steep", lambda: R.install(model, (1e7, 0.0)))):
        install()
        run = mem.run(place, *run_args)
        with torch.no_grad(), T.autocast(dev, cfg):
            outs[name] = mem.chunk(0, x, run).float()
    d = (outs["canonical"] - outs["steep"]).abs().unflatten(-1, (M.SLOTS, -1)).amax(-1)
    res["steep_vs_canonical_read_maxabs"] = float(d.max())
    res["steep_vs_canonical_cells_differing"] = int((d > 1e-4).sum())
    res["read_scale"] = float(outs["canonical"].abs().mean())
    # G1's gradient at zero
    R.install(model)
    mem.retrieval.data.zero_()
    mem.retrieval.requires_grad_(True)
    out = step(model, cfg, seed, chunk, dict(st, place=st["place"]), rows, S)
    out[0]["g1"].backward()
    res["grad_at_zero"] = mem.retrieval.grad.tolist()
    res["g1"] = float(out[0]["g1"])
    (RUN / "parity.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1), flush=True)


def fit(dev, updates, lr=0.05):
    model, cfg, seed, streams, st = load(dev)
    coef = R.install(model)
    coef.requires_grad_(True)
    opt = torch.optim.Adam([coef], lr=lr)
    S = cfg["data"]["chunk_steps"][0]
    log = open(RUN / "fit.jsonl", "a")
    t0 = time.time()
    for u in range(updates):
        chunk = streams.next(S)
        opt.zero_grad(set_to_none=True)
        parts = micro_rows(cfg, S)
        g1s = []
        for rows in parts:
            out = step(model, cfg, seed, chunk, st, rows, S)
            g1 = out[0]["g1"]
            if g1.requires_grad:
                (g1 / len(parts)).backward()
            g1s.append(float(g1))
            advance(st, rows, out)
            del out, g1
        grad = None if coef.grad is None else coef.grad.tolist()
        if coef.grad is not None:
            opt.step()
        st["update"] += 1
        rec = {"u": u + 1, "coef": coef.tolist(), "grad": grad, "g1": float(np.mean(g1s)),
               "sec": round(time.time() - t0, 1), "peak_gib": round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)}
        log.write(json.dumps(rec) + "\n"), log.flush()
        if (u + 1) % 10 == 0 or u == 0:
            print(json.dumps(rec), flush=True)
        if (u + 1) % 50 == 0:
            torch.save({"coef": coef.detach().cpu(), "update": u + 1}, RUN / "coef.pt")
    torch.save({"coef": coef.detach().cpu(), "update": updates}, RUN / "coef.pt")


@torch.no_grad()
def heldout(dev, chunks):
    """G1 on the same chunks, same noise, under three reads: canonical, an even blend (0, 0), the learned (a, b).
    The state advances with the canonical read. Paired by microbatch."""
    model, cfg, seed, streams, st = load(dev)
    learned = torch.load(RUN / "coef.pt")["coef"].tolist()
    S = cfg["data"]["chunk_steps"][0]
    rows_out = []
    for k in range(chunks):
        chunk = streams.next(S)
        for i, rows in enumerate(micro_rows(cfg, S)):
            vals = {}
            for name in ("canonical", "even", "learned"):
                if name == "canonical":
                    canonical()
                else:
                    R.install(model)
                    model.denoiser.place.retrieval.data = torch.tensor((0.0, 0.0) if name == "even" else learned, device=dev)
                torch.manual_seed(1000 * k + i), torch.cuda.manual_seed(1000 * k + i)
                out = step(model, cfg, seed, chunk, st, rows, S)
                vals[name] = float(out[0]["g1"])
                if name == "canonical":
                    keep = out
            advance(st, rows, keep)
            rows_out.append(vals)
        st["update"] += 1
        if (k + 1) % 10 == 0:
            print(k + 1, {n: float(np.mean([r[n] for r in rows_out])) for n in rows_out[0]}, flush=True)
    x = {n: np.array([r[n] for r in rows_out]) for n in rows_out[0]}
    rng = np.random.default_rng(0)
    res = {"learned_coef": learned, "microbatches": len(rows_out), "mean": {n: float(v.mean()) for n, v in x.items()}}
    for a, b in (("learned", "canonical"), ("even", "canonical"), ("learned", "even")):
        d = (x[a] - x[b]) / x[b]
        boot = d[rng.integers(len(d), size=(4000, len(d)))].mean(1)
        res[f"{a}_vs_{b}_relative"] = {"mean": float(d.mean()), "ci95": np.quantile(boot, [0.025, 0.975]).tolist()}
    (RUN / "heldout.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1), flush=True)


if __name__ == "__main__":
    RUN.mkdir(exist_ok=True)
    dev = torch.device("cuda")
    if sys.argv[1] == "parity":
        parity(dev)
    elif sys.argv[1] == "heldout":
        heldout(dev, int(sys.argv[2]))
    else:
        fit(dev, int(sys.argv[2]))
