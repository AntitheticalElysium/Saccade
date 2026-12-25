"""The 3D memory's address on Craftax: the points that project into a cell of the top-down view must be exactly the sightings
that the canonical integer address finds, in the same order. Real training streams, every frame of three 256-step chunks.

    PYTHONPATH=. python -P parity.py canonical OUT        # saccade/'s own candidates
    PYTHONPATH=<this folder> python -P parity.py arm OUT  # the arm's, compared
"""
import sys

import numpy as np
import torch

P, B, dev = 8, 4, torch.device("cuda")


def canonical(out):
    from saccade import data as D, model as M, train as TR
    cfg = TR.load_cfg()
    cfg["data"]["corpora"] = cfg["data"]["corpora"][:1]
    eps = sorted(D.load_split(cfg)["monitor"], key=lambda e: -e.T)[:12]
    m = M.M0(cfg).to(dev)
    TR.set_location(m, cfg)
    s = D.Streams(eps, B, P, 0, cfg["memory"]["sensor"])
    c = s.next(768)
    keep = {k: c[k] for k in ("position", "world", "episode", "valid")}
    mem = m.denoiser.place
    store = mem.store(B, 776, dev)
    t = TR.tensors(keep, dev)
    world = t["world"].masked_fill(~t["valid"], -1)
    store.append(slice(0, 776), torch.zeros(1, device=dev), t["position"], world, t["episode"])
    lane, row = (q.flatten() for q in torch.meshgrid(torch.arange(B, device=dev), torch.arange(776, device=dev), indexing="ij"))
    src, where, spans = store.candidates(lane, row, t["position"].flatten(0, 1), world.flatten(), t["episode"].flatten(), 776)
    np.savez(out, **keep, src=src.cpu(), where=where.cpu(), spans=spans.cpu())
    print("canonical", len(src), "sightings,", int(spans[:, 1].sum()), "candidates")


def arm(out):
    from saccade import model as M, space as SP, train as TR
    a, cfg = dict(np.load(out)), TR.load_cfg()
    cfg["memory"].update(cells=63, covers=[3 * 9 + 4])                  # the display below, the player's sprite
    mem = M.PlaceMemory(cfg).to(dev)
    store = mem.store(B, 776, dev)
    pos = torch.as_tensor(np.stack([SP.grid(p.astype(np.float64)) for p in a["position"]]), device=dev)
    world = torch.as_tensor(np.where(a["valid"], a["world"], -1), device=dev)
    life = torch.as_tensor(a["episode"], device=dev)
    store.append(slice(0, 776), torch.zeros(1, device=dev), pos, world, life)
    lane, row = (q.flatten() for q in torch.meshgrid(torch.arange(B, device=dev), torch.arange(776, device=dev), indexing="ij"))
    src, where, spans, pair = store.candidates(lane, row, pos.flatten(0, 1), world.flatten(), life.flatten(), 776)
    src, spans, src0, spans0 = src.cpu().numpy(), spans.cpu().numpy(), a["src"], a["spans"]
    assert (spans[:, 1] == spans0[:, 1]).all() and (where.cpu().numpy() == a["where"]).all()
    expand = lambda q: np.repeat(q[:, 0] - np.r_[0, np.cumsum(q[:, 1])[:-1]], q[:, 1]) + np.arange(q[:, 1].sum())
    assert (src[expand(spans)] == src0[expand(spans0)]).all()
    assert float((pair.amax(0) - pair.amin(0)).max()) < 1e-4             # one depth, one distance, one direction, every point at its cell's centre
    print("equal:", int(spans[:, 1].sum()), "candidates of", len(spans), "queries, same rows, same order; every view says the same of every other")


{"canonical": canonical, "arm": arm}[sys.argv[1]](sys.argv[2])
