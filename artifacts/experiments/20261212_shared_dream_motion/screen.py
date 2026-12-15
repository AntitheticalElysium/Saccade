"""Balanced move/stay interventions with factual history and identical commands and diffusion draws."""

import json
import sys

import numpy as np
import torch

from saccade import data as D
from saccade import train as T

from .common import ORIG, OUT
from .live import World, gather, measured


def plan():
    path = OUT / "screen_roots.json"
    if path.exists():
        return json.loads(path.read_text())
    cfg = T.load_cfg()
    split = D.load_split(cfg)
    excluded = {i["key"] for z in json.load(open(ORIG / "panels.json"))["panels"].values() for i in z["items"]}
    # Only the judge uses these empirically observed alternatives.
    with np.load(T.ROOT / cfg["memory"]["sensor"] / "s0_train_labels.npz") as z:
        p = z["s_pos"].astype(int)
        valid = np.ones(len(p) - 1, bool)
        valid[np.cumsum(z["ep_T"] + 1)[:-1] - 1] = False
        steps = np.diff(p, axis=0)[valid]
        acts = z["t_action"]
        choices = {int(a): np.unique(steps[acts == a], axis=0) for a in np.unique(acts)}
    rng = np.random.default_rng(91607)
    rows = []
    used = []
    for j in rng.permutation(len(split["dev"])):
        ep = split["dev"][int(j)]
        if ep.key in excluded or ep.T < 96:
            continue
        pos = D.position(cfg["memory"]["sensor"], ep, np.arange(ep.T + 1))
        delta = np.diff(pos, axis=0)
        a = D.RP.episode_fields(ep.shard, ep.slot)["actions_taken"].numpy()
        allowed = np.array([len(choices[int(x)]) == 2 for x in a])
        block = np.flatnonzero(allowed & (delta == 0).all(1) & (np.arange(len(a)) >= 48))
        move = np.flatnonzero(allowed & (delta != 0).any(1) & (np.arange(len(a)) >= 48))
        if min(len(move), len(block)) < 2:
            continue
        for category in (move, block):
            for t in rng.choice(category, 2, replace=False):
                atoms = choices[int(a[t])]
                other = atoms[(atoms != delta[t]).any(1)][0]
                rows.append(
                    dict(
                        ep=ep.key, t=int(t + 1), action=int(a[t]), step=delta[t].tolist(), alternate=other.tolist()
                    )
                )
        used.append(ep.key)
        if len(used) == 48:
            break
    assert len(rows) == 192
    path.write_text(json.dumps(rows, indent=1) + "\n")
    return rows


@torch.no_grad()
def main(writer, seed, kind):
    out = OUT / f"screen_{writer}_{seed}_{kind}.npz"
    if out.exists():
        return
    torch.set_num_threads(2)
    world = World(writer, seed, kind)
    rows = plan()
    lookup = {e.key: e for e in D.load_split(world.cfg)["dev"]}
    result = {}
    for left in range(0, len(rows), 8):
        batch = rows[left : left + 8]
        eps = [lookup[r["ep"]] for r in batch]
        n = len(batch)
        warm = 40
        c = gather(world, eps, [r["t"] - warm for r in batch], warm + 1, 84319 + left)
        base = world.prefix(c, warm, 56111 + left)
        dev = world.device
        factual = torch.tensor([r["step"] for r in batch], device=dev)[:, None]
        alt = torch.tensor([r["alternate"] for r in batch], device=dev)[:, None]
        assert torch.equal(factual, c["position"][:, warm:] - base.xy)
        prev = base.p[:, 0].float()
        oldclass = world.reader(prev, base.v[:, 0].float())
        f = c["frames"][:, warm]
        rp, rv = world.m.perception.periphery(f)
        rc = world.reader(rp.float(), rv.float())
        real = f.reshape(n, 9, 7, 9, 7, 3).transpose(2, 3).reshape(n, 81, 147)[:, :63].float() / 127.5 - 1

        def store(key, array):
            result.setdefault(key, []).append(array)

        for key, arr in zip(("real_tok", "real_cls", "real_conf"), measured(prev, rp.float(), oldclass, rc)):
            store(key, arr)
        store("true", factual[:, 0].cpu().numpy())
        store("alternative", alt[:, 0].cpu().numpy())
        store("ep", np.array([r["ep"] for r in batch]))
        for arm, geometry, scene in [
            ("factual", factual, factual),
            ("alternate", alt, alt),
            ("cue_only", factual, alt),
            ("bank_only", alt, factual),
        ]:
            st = base.fork()
            new, cls, rgb, _, _ = world.generate(st, c, warm, geometry, 91481 + left, scene=scene, advance=False)
            for key, arr in zip(("tok", "cls", "conf"), measured(prev, new, oldclass, cls)):
                store(f"{arm}_{key}", arr)
            store(f"{arm}_mse", (rgb - real).square().mean((1, 2)).cpu().numpy())
            if arm == "factual":
                native = new
            else:
                store(f"{arm}_visual_effect", (new - native).square().mean((1, 2)).cpu().numpy())
    np.savez_compressed(out, **{k: np.concatenate(v) for k, v in result.items()})
    print("screen complete", writer, seed, kind, flush=True)


if __name__ == "__main__":
    if len(sys.argv) == 1:
        plan()
    else:
        main(sys.argv[1], int(sys.argv[2]), sys.argv[3])
