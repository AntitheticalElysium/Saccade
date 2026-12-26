"""What do the motor's questions look for? Nobody told them, so we read it: where their attention goes, on held-out recorded games asked again.

    PYTHONPATH=.:../20261222_maze_3d python -P questions.py [CHECKPOINT]      # none: before any lesson

At moments when the teacher has noticed the thing asked for and doesn't see it now, per question (round, token, head) after the look: the share of its
attention on memories of that thing, against the share if it looked at every memory equally; on the empty answer; the median age it goes to; and how far
its blended answer points from the thing. Then the empty answer's share when the thing has never been seen: a question should be able to come back empty.
"""
import functools, sys
from pathlib import Path

import numpy as np
import torch
import yaml

import lessons as L
import train as T
from motor import Motor, body
from saccade import data as D, space as SP
from world import DEV, World

RAW = Path.home() / ".cache/saccade_runs/20261223_maze_judge/raw"


@functools.lru_cache(64)
def shows(key):
    """Which thing each cell of a recorded game shows [frames, 81, 6]: at least 4 of its 49 pixels."""
    _, g, j = key.split(":")
    x = np.load(RAW / f"raw-{int(g):05d}.npz")[f"{j}_shown"].reshape(-1, 9, 7, 9, 7).transpose(0, 1, 3, 2, 4).reshape(-1, 81, 49)
    return torch.from_numpy(np.stack([(x == o).sum(-1) >= 4 for o in range(1, 7)], -1)).to(DEV)


@torch.no_grad()
def read(world, motor, games, facts, steps, chunks, n=16, seed=0):
    streams, s, past, rows = L.Lessons(games, facts, n, world.P, seed), world.begin(n, 1001 + 2 * steps), {}, []
    for _ in range(chunks):
        for a, cc, seen, store in world.lessons(T.tensors(streams.next(steps)), s, 1):
            asked = []
            *_, past[a] = motor(seen, store, T.goals(world, cc, CFG["motor"]["goal_depths"]), past.get(a), asked=asked)
            mem = asked.pop()                                            # (one stream: its row of the store is its row of the table)
            row, cell, real = mem.idx.clamp(min=0).long() // 81, mem.idx.clamp(min=0).long() % 81, mem.idx >= 0
            game = streams.games.get(int(cc["world"][0, -1]))
            on = (cc["world"][0, world.P:] == cc["world"][0, -1]) & (cc["ts"][0, world.P:] > 100)            # one game, and some past
            if game is None or not on.any():
                continue
            t = cc["ts"][0, world.P:].cpu().numpy()
            goal = torch.as_tensor(game["goal"][t], device=DEV)
            thing = torch.as_tensor(game["objects"], device=DEV)[goal]   # [S, 3]
            g, w = seen.pose[0], torch.stack(asked).unflatten(3, (2, -1))[:, :, :, 1]                        # after the look: [rounds, S, H, T, 1 + n]
            here = (store.point[0, row, cell, :3] - SP.eye(g)[:, None]) @ body(g).transpose(1, 2)
            at = (row - seen.start[0][:, None]).clamp(min=0)             # the frame of its game that a memory is of
            hit = shows(game["key"])[at, cell, goal[:, None]] & real
            share = torch.einsum("rshtn,sn->rsth", w[..., 1:], hit.float())
            full = w[..., 1:].sum(-1).clamp(min=1e-6)
            point = torch.einsum("rshtn,snd->rsthd", w[..., 1:], here) / full.transpose(2, 3)[..., None]
            true = torch.einsum("sij,sj->si", body(g), thing - SP.eye(g))
            off = (point - true[None, :, None, None])[..., :2].norm(dim=-1)
            age = (seen.row[0][:, None] - row).clamp(min=0).float()
            old = torch.einsum("rshtn,sn->rsth", w[..., 1:], age.add(1).log()) / full.transpose(2, 3)
            for i in torch.nonzero(on)[::4, 0].tolist():                 # (neighbours in time say the same)
                rows.append((int(cc["known"][0, world.P + i]), int(cc["shown"][0, world.P + i]), int(hit[i].sum()), float(hit[i].float().mean()), float(true[i].norm()),
                             share[:, i].cpu(), w[:, i, :, :, 0].transpose(1, 2).cpu(), off[:, i].cpu(), old[:, i].cpu()))
    return rows


def main():
    world = World(CFG["world"]["checkpoint"], 0)
    torch.manual_seed(0)
    motor = Motor(CFG, world.cfg).to(DEV).eval()
    T.spread(world, motor, *L.recorded(world.cfg, "monitor"), 64)
    if len(sys.argv) > 1:
        motor.load_state_dict(torch.load(sys.argv[1], map_location="cpu", weights_only=False)["motor"])
    games, facts = L.recorded(world.cfg, "probe")
    rows = read(world, motor, [e for e in games if D.episode_fields(e)["size"] == 15], facts, 64, 15)
    must, never = [r for r in rows if r[0] and not r[1] and r[2] >= 3], [r for r in rows if not r[0] and not r[2]]
    share, none, off, old = (torch.stack([r[k] for r in must]) for k in (5, 6, 7, 8))        # [moments, rounds, tokens, heads]
    even, far = np.mean([r[3] for r in must]), np.median([r[4] for r in must])
    lost = torch.stack([r[6] for r in never]).mean(0) if never else none.mean(0) * 0
    print(f"{len(must)} moments that must remember the thing ({far:.0f} m away), {len(never)} when it has never been seen; attention on it if spread evenly {100 * even:.2f}%")
    print("round token head   care for looks, situations   on the thing   nothing (never seen)   typical age   blended answer off by")
    q = [(float(share[:, r, t, h].mean()), r, t, h) for r in range(share.shape[1]) for t in range(share.shape[2]) for h in range(share.shape[3])]
    care = [a.care.detach().cpu() for a in motor.asks.values()]
    for v, r, t, h in sorted(q, reverse=True)[:24]:
        print(f"{r + 1:3d} {t + 1:5d} {h + 1:4d} {16 * care[r][0, h]:12.1f} {16 * care[r][1, h]:10.1f} {100 * v:17.1f}% {100 * none[:, r, t, h].mean():11.1f}% ({100 * lost[r, t, h]:.0f}%) "
              f"{old[:, r, t, h].mean().exp() - 1:12.0f} {off[:, r, t, h].median():16.2f} m")
    print("by head, all rounds and tokens: on the thing", [f"{100 * share[..., h].mean():.1f}%" for h in range(4)], "typical age", [f"{old[..., h].mean().exp() - 1:.0f}" for h in range(4)],
          "nothing", [f"{100 * none[..., h].mean():.1f}%" for h in range(4)], "nothing, never seen", [f"{100 * lost[..., h].mean():.1f}%" for h in range(4)])


CFG = yaml.safe_load((Path(__file__).parent / "motor.yaml").read_text())
if __name__ == "__main__":
    main()
