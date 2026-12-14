"""Require numerical replay parity before batching any follower in a scored run."""

import json
import time

import torch

from saccade import data as D

from .common import OUT
from .live import World, gather
from .packed import followers


@torch.no_grad()
def main():
    torch.set_num_threads(2)
    receipt = {}
    for w in ("ridge", "mub_min"):
        kinds = ("visual", "global", "none", "innovation", "centered")
        worlds = {k: World(w, 73034, k) for k in kinds}
        plain = worlds["none"]
        cfg = plain.cfg
        eps = [e for e in D.load_split(cfg)["dev"] if e.T >= 128][:4]
        c = gather(plain, eps, [0] * 4, 96, 45218)
        bases = {k: world.prefix(c, 64, 7749) for k, world in worlds.items()}
        tested = {}
        for group_size in (5, 2, 3, 4):
            kinds = list(worlds)[:group_size]
            group_worlds = [worlds[k] for k in kinds]
            first = [bases[k].fork() for k in kinds]
            second = [bases[k].fork() for k in kinds]
            maxp = maxrgb = maxstate = 0.0
            arg_errors = 0
            total = 0
            clock = [0.0, 0.0]
            for h in range(16):
                t = 64 + h
                sl = slice(t, t + 1)
                d = c["position"][:, sl] - c["position"][:, t - 1 : t]
                fix, r, dead = c["fixation"][:, sl], c["reward"][:, sl], c["terminated"][:, sl]
                torch.cuda.synchronize()
                start = time.perf_counter()
                seq = [
                    worlds[k].generate(st, c, t, d, 41877 + t, fixed=(fix, r, dead), quality=True)
                    for k, st in zip(kinds, first)
                ]
                seq_fine = [worlds[k].last_fine for k in kinds]
                torch.cuda.synchronize()
                mid = time.perf_counter()
                packed = followers(plain, group_worlds, second, c, t, d, 41877 + t, (fix, r, dead))
                torch.cuda.synchronize()
                end = time.perf_counter()
                clock[0] += mid - start
                clock[1] += end - mid
                for j, (a, b) in enumerate(zip(seq, packed)):
                    for x, y in (
                        (seq_fine[j], worlds[kinds[j]].last_fine),
                        (first[j].belief, second[j].belief),
                        (first[j].rec, second[j].rec),
                        (first[j].v, second[j].v),
                        (a[-1], b[-1]),
                    ):
                        maxstate = max(maxstate, (x - y).abs().max().item())
                    maxp = max(maxp, (a[0] - b[0]).abs().max().item())
                    maxrgb = max(maxrgb, (a[2] - b[2]).abs().max().item())
                    arg_errors += int((a[1].argmax(-1) != b[1].argmax(-1)).sum())
                    total += a[1].shape[0] * 63
            for a, b in zip(first, second):
                for aa, bb in zip(a.cache["kv"], b.cache["kv"]):
                    for x, y in zip(aa, bb):
                        maxstate = max(maxstate, (x - y).abs().max().item())
                for attr in ("W", "P") if w == "ridge" else ("coefficients", "mass", "assigned"):
                    x, y = getattr(a.bank, attr), getattr(b.bank, attr)
                    maxstate = max(maxstate, (x - y).abs().max().item())
            tested[group_size] = dict(
                max_state=maxstate,
                max_p=maxp,
                max_rgb=maxrgb,
                terrain_disagreements=arg_errors,
                terrain_count=total,
                seconds=clock,
                usable=maxstate == 0 and maxp == 0 and maxrgb == 0 and not arg_errors and clock[1] < clock[0],
            )
            if group_size == 2 and not tested[5]["usable"] and not tested[2]["usable"]:
                break
        receipt[w] = tested
    (OUT / "batch_parity.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print("batch parity", receipt, flush=True)


if __name__ == "__main__":
    main()
