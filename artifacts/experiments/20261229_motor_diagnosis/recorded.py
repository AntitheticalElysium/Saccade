"""A motor's answers on the 96 recorded walks that no motor learned from, asked again for things drawn anew (the same draws for every motor).

    [MOTOR=NAME] ./run.sh recorded        # -> recorded-dev.pt beside its checkpoint (steer.py). Two minutes on the card
"""
import time

import numpy as np
import torch

import lessons as L
import train as T
from motor import Motor
from world import DEV, World


@torch.no_grad()
def answers(checkpoint, to, S=64, n=16, last=960):
    ck, tic, rows = torch.load(checkpoint, map_location="cpu", weights_only=False), time.time(), []
    cfg = ck["cfg"]
    world = World(cfg["world"]["checkpoint"], 0)
    motor = Motor(cfg, world.cfg).to(DEV).eval()
    motor.load_state_dict(ck["motor"])
    games, facts = L.recorded(world.cfg, "dev")
    for b in range(0, len(games), n):
        s = L.Lessons(games[b:b + n], facts, n, world.P, 5)
        s.queue[0] = list(range(n))                                      # each stream one walk of this batch, from its start
        s.cur, s.at = [s._pull(0) for _ in range(n)], [(0, 0)] * n
        info = [s.games[u] for _, u in s.cur]
        state, past, got = world.begin(n, 1001 + S + max(world.P, S)), {}, [[] for _ in range(n)]
        for _ in range(0, last, S):
            c = T.tensors(s.next(S))
            for i, few, seen, store in world.lessons(c, state, 4):
                logits, _, past[i] = motor(seen, store, T.goals(world, few, cfg["motor"]["goal_depths"]), past.get(i))
                for k, z in enumerate(logits):
                    got[i + k].append(z.float().cpu().numpy())
            look = iter(c["fixation"][:, -world.P:].tolist())
            s.hist = [[(*r[:3], *xy) for r, xy in zip(h, next(look), strict=True)] for h in s.hist]
        k = np.arange(last)
        rows += [dict(key=f["key"], goal=f["goal"][:last], teach=f["teach"][k, f["goal"][:last]], known=f["noticed"][k, f["goal"][:last]], shown=f["shown"][k, f["goal"][:last]], logits=np.concatenate(g)[:last])
                 for f, g in zip(info, got)]
    torch.save(rows, to)
    a, y = np.concatenate([r["logits"].argmax(1) for r in rows]), np.concatenate([r["teach"] for r in rows])
    print(f"{len(rows)} walks, like the teacher {100 * (a == y)[y < 6].mean():.1f}%  ({time.time() - tic:.0f} s)", flush=True)
