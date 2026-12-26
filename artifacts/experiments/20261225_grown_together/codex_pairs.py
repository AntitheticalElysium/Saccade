"""Codex's test of whether the motor does as it is told (../20261226_memory_review/CONSISTENT.md), on another checkpoint: its 386 pairs of commands in 10 mazes, lived and asked by its own
programs, on the processor. Beside its own figures: 5 and 17 right at 2,500 and 5,000 updates, 157 for December's motor. Nothing is written in its folder.

    CUDA_VISIBLE_DEVICES= ../../../.venv/bin/python codex_pairs.py CHECKPOINT_NUMBER OUT.npz [MAZE ...]
    CUDA_VISIBLE_DEVICES= ../../../.venv/bin/python codex_pairs.py table OUT.npz
"""
import json, sys
from pathlib import Path

import numpy as np

REVIEW = Path(__file__).resolve().parent.parent / "20261226_memory_review"
sys.path.append(str(REVIEW))


def main(number, out, *mazes):
    import torch
    import consistent as C
    from maze_cpu import net, prep

    model, cfg, agent = net(int(number))
    legal, plan, rows, heeds = json.loads((REVIEW / "legal.json").read_text()), np.load(REVIEW / "legal.npz"), [], []
    with torch.no_grad():
        for i in map(int, mazes or C.PICK):
            m, windows, ids, xy, _ = C.data(i)
            cue, span = plan[f"{i}_sequence"].astype(int), np.arange(1000)
            on = (span >= legal[str(i)]["start"]) & (span < legal[str(i)]["end"]) & (cue[:-1] == m["other"]) & m["eligible"] & m["choice"]
            windows, said = [int(a) for a in windows if on[a + 8:a + 64].any()], []
            for live in (lambda: prep(i, model, cfg)[:2], lambda: C.episode(i, model, cfg, cue, plan[f"{i}_rewards"])) if windows else ():
                w, st = live()                                           # the walk under the instructions it had, then under the other ones
                said.append([C.probe(model, cfg, w, st, agent, m, ids, xy, a)[:2] for a in windows])
                del w, st
            for a, (own, seen), (other, sees) in zip(windows, *said):
                t = np.arange(a + 8, a + 64)
                q = t[on[t]] - a
                rows.append(np.concatenate([np.stack([np.full(len(q), i), q + a, m["goalcmd"][q + a], m["altcmd"][q + a]], 1), own[q], other[q]], 1).astype(np.float32))
                heeds.append(np.stack([x.reshape(64, -1, 5)[q][..., 1:3] for x in (seen, sees)], 1))         # how much each question attends to patches of the first thing, and of the other
            print(f"maze {i}: {sum(map(len, rows))} pairs so far", flush=True)
    np.savez_compressed(out, rows=np.concatenate(rows), heeds=np.concatenate(heeds))
    table(out)


def pairs(path):
    """How many pairs, in how many mazes; how many are right under both instructions, and for how many the command changes; then, with their intervals: both right; it goes to what is asked rather
    than to the other; and how much more one question attends to a thing when it is asked for (the question that does so best on the other mazes, as Codex chooses it)."""
    from paired import ci_diff
    z = np.load(path)
    r, h = z["rows"], z["heeds"]
    a, b, x, y = r[:, 2], r[:, 3], r[:, 4:10].argmax(1), r[:, 10:].argmax(1)
    gain, best = .5 * (h[:, 0, :, 0] - h[:, 1, :, 0] + h[:, 1, :, 1] - h[:, 0, :, 1]), np.zeros(len(r), int)
    for i in np.unique(r[:, 0]):
        best[r[:, 0] == i] = gain[r[:, 0] != i].mean(0).argmax()
    both, change = (x == a) & (y == b), x != y
    of = lambda v: ci_diff(np.asarray(v, float), r[:, 0])
    return len(r), len(np.unique(r[:, 0])), int(both.sum()), int(change.sum()), of(both), of(.5 * ((x == a) * 1. - (y == a) + (y == b) - (x == b))), of(gain[np.arange(len(r)), best])


def table(path):
    n, mazes, both, change, *v = pairs(path)
    show = [f"{100 * a:.1f} [{100 * b:.1f}, {100 * c:.1f}]" for a, b, c in v]
    print(f"{path}: {n} pairs in {mazes} mazes. Both right {both}, {show[0]} %; the command changes {change}; goes to what is asked rather than to the other {show[1]} points; "
          f"one question's attention follows what is asked by {show[2]} points")


if __name__ == "__main__":
    table(sys.argv[2]) if sys.argv[1] == "table" else main(*sys.argv[1:])
