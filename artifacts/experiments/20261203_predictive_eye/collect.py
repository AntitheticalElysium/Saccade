"""Make matched TRAIN/VAL/DEV pairs from the same frozen P1.5 tape."""
import argparse
import importlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

ARGS = sys.argv[1:]
sys.argv = sys.argv[:1]
P = importlib.import_module("artifacts.experiments.20261203_eye_evidence_cpu.probe")
E, M, D, C = P.E, P.M, P.D, P.C
HERE = Path(__file__).resolve().parent
OUT = HERE / "run"
MAP = P.MAP_WINDOWS
WIN = P.WIN
KINDS = ("zombies", "cows", "skeletons", "arrows")


def open_panel(cfg, split, n):
    if split == "dev":
        sub, eps, grids, offsets, length = E.readout_panel(cfg, False)
        return eps[:n], sub, grids[:n], offsets, length
    train = [e for e in D.load_split(cfg)["train"] if e.T >= 192]
    ix = np.random.default_rng(120320).permutation(len(train))[:112]
    chosen = ix[:96] if split == "train" else ix[96:]
    return [train[j] for j in chosen[:n]], None, None, None, 192


def full_pixels(frames):
    n = len(frames)
    return (frames.reshape(n, 9, 7, 9, 7, 3)
            .transpose(2, 3).reshape(n, 81, 147))


@torch.no_grad()
def batch(model, eps, split, ids, labels, grids, offsets, length, rng):
    size = len(ids)
    fixes = C.CENTRES[rng.integers(49, size=(size, length))]
    c = E.TR.tensors(D.gather(eps, [[(ep, ep+1, t, *fixes[j, t].tolist()) for t in range(length)]
                                 for j, ep in enumerate(ids)]), torch.device("cpu"))
    frames = c["frames"]
    p0 = P.encode(model, frames.flatten(0, 1), fixes.flatten(0, 1))
    p, g, v = (x.unflatten(0, (size, length)) for x in p0.parts())
    _, records = model.record.scan(p, c["first"], model.record.zero(size))
    base = model.belief.percept_embed(M.Percept(p, g, v, fixes), records)
    carry = model.belief.initial(size, "cpu")
    interval = 8 if split == "dev" else 4
    rows = []
    for t in range(length-1):
        if t >= 16 and t % interval == 0:
            rr = np.arange(size)
            wins = rng.integers(49, size=size)
            kind = np.zeros(size, dtype=np.int8)
            if split == "dev":
                occ = np.stack([grids[e]["grid"][t].reshape(-1) for e in ids]) > 0
                count = occ[:, WIN[MAP]].sum(-1)
                active = np.flatnonzero(count.max(1)>0)
                rr = np.r_[rr, np.arange(size), active]
                wins = np.r_[wins, np.full(size, P.HUD_WINDOW), MAP[count[active].argmax(1)]]
                kind = np.r_[kind, np.ones(size, dtype=np.int8), np.full(len(active), 2, dtype=np.int8)]
            fix = C.CENTRES[wins]
            crop = M.crop(frames[rr, t], fix)
            g_pair = E.fovea(model.perception, torch.cat([crop, E.blurred_crop(crop, model.perception.acuity)]))
            updated = M.Percept(p[rr, t].repeat(2, 1, 1), g_pair, v[rr, t].repeat(2, 1), fix.repeat(2, 1))
            emb = model.belief.percept_embed(updated, records[rr, t].repeat(2, 1, 1))
            info = {k: c[k][rr] for k in ("reward", "terminated", "action")}
            b, _ = P.step(model, emb, info, t, E.doubled(M.carry_rows(carry, rr)), 2)
            pair = torch.stack(b[:, 1].float().chunk(2), 1)
            fg = torch.stack(g_pair.chunk(2), 1)
            row = dict(p=p[rr, t+1].half(), v=v[rr, t+1].half(), pix=full_pixels(frames[rr, t+1]),
                       belief=pair, glimpses=fg.half(), cells=M.window(fix), ep=torch.tensor(ids)[rr],
                       ts=torch.full((len(rr),), t), win=torch.from_numpy(wins), kind=torch.from_numpy(kind))
            if split == "dev":
                occupied = []
                night = []
                stable = []
                hud_same = []
                for q in rr:
                    e = ids[q]
                    pos = grids[e]["pos"][t:t+2]
                    still = np.array_equal(pos[0], pos[1])
                    before, after = grids[e]["grid"][t:t+2].reshape(2, 63)
                    occupied.append(np.r_[(before > 0) & (before == after) & still, np.zeros(18, bool)])
                    night.append(labels["s_light"][offsets[e]+t]<0.5)
                    stable.append(still)
                    hud_now = labels["s_body"][offsets[e]+t: offsets[e]+t+2, :3]
                    hud_same.append(still and np.array_equal(hud_now[0], hud_now[1]))
                row.update(occupied=torch.tensor(np.array(occupied)), night=torch.tensor(night),
                           still=torch.tensor(stable), hud_same=torch.tensor(hud_same))
            rows.append(row)
        _, carry = P.step(model, base[:, t], c, t, carry, 1)
    return {k: torch.cat([r[k] for r in rows]) for k in rows[0]}


def run(args):
    torch.set_num_threads(args.threads)
    M.FunctionalMamba3.forward = P.REF.mamba3_cpu
    model, cfg, _ = E.load("start")
    model.requires_grad_(False)
    eps, labels, grids, offsets, length = open_panel(cfg, args.split, args.episodes)
    rng = np.random.default_rng({"train":120321, "val":120322, "dev":120323}[args.split])
    rows = []
    for j in range(0, len(eps), 6):
        ids = list(range(j, min(j+6, len(eps))))
        rows.append(batch(model, eps, args.split, ids, labels, grids, offsets, length, rng))
        print(args.split, "episodes", j+len(ids), "records", sum(len(r["ep"]) for r in rows), flush=True)
    out = {k: torch.cat([r[k] for r in rows]) for k in rows[0]}
    if args.split != "dev":
        assert "night" not in out and "occupied" not in out
    out["source"] = [(ep.shard, ep.slot) for ep in eps]
    dest = OUT / (args.name or f"{args.split}.pt")
    torch.save(out, dest.with_suffix(".tmp"))
    dest.with_suffix(".tmp").replace(dest)
    print(dest, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=("train", "val", "dev"))
    p.add_argument("--episodes", type=int, default=96)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--name")
    run(p.parse_args(ARGS))
