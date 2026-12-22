"""The judge itself, on the CPU: its ages against Codex's independent census, its decision on planted results, and one pass over real
mazes with Codex's CPU form of the kernel (20261222_launch_review/cpu_paths.py) and the belief stubbed (its kernel needs a GPU).
Run: PYTHONPATH=<this folder> CUDA_VISIBLE_DEVICES= python -P test_recall.py"""
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "20261222_launch_review")]
import cpu_paths
import recall as R
from saccade import data as D, model as M, train as TR

N, K = 96 * 24 * 81, 8


def planted():
    """Codex's panel (his dev.npz) as our facts: strict ages in column 6, sky where the distance is 99 m or more."""
    a = np.load(HERE.parent / "20261222_launch_review/dev.npz")["rows"]
    seen = np.where(a[:, 3] > 99, -1, a[:, 6])
    f = np.stack([a[:, 1], a[:, 2], np.tile(np.arange(81), 96 * 24), seen, a[:, 8], a[:, 16], a[:, 4], np.ones(N), np.zeros(N), np.zeros(N)], 1)
    return f, np.random.default_rng(0).gamma(2, 0.1, (N, 1, 1)) + np.random.default_rng(1).normal(0, 0.02, (N, 4, K))


def decisions():
    f, base = planted()
    seen, moves = f[:, 3], np.zeros((10, 3, 5))
    verdict = lambda e: R.report(f, e, moves, 96)["verdict"]
    assert int((seen >= 65).sum()) == 17866 and int((seen == 0).sum()) == 9400
    gain = base.copy()
    gain[seen >= 65, 0] -= 0.02
    recent = base.copy()
    recent[(seen >= 1) & (seen < 65), 0] -= 0.2                         # helps only where the frames before already show it
    places = base.copy()
    places[seen >= 65, 0] -= 0.02
    places[seen >= 65, 3] -= 0.02                                        # the places alone explain the gain
    harm = base.copy()
    harm[seen >= 65, 0] += 0.02
    got = [verdict(x) for x in (gain, recent, places, harm, base)]
    print("planted gain, recent only, places only, harm, nothing ->", got)
    assert got[0] == "gain" and got[3] == "harm" and "gain" not in got[1:3] + got[4:]


def ages():
    a = np.load(HERE.parent / "20261222_launch_review/dev.npz")["rows"].reshape(96, 24, 81, -1)
    cfg = TR.load_cfg()
    dev = D.load_split(cfg)["dev"]
    size = [D.episode_fields(e)["size"] for e in dev]
    mazes = [e for s in (9, 15) for e in [e for e, q in zip(dev, size) if q == s]]
    for m in (0, 31, 48, 77, 95):
        g, h = (torch.as_tensor(D.episode_fields(mazes[i])["geometry"].numpy()) for i in (m, m ^ 1))
        for q in a[m]:
            t = int(q[0, 2])
            seen, own = R.sightings(g, t, 4)
            other = R.sightings(torch.cat([h[:t], g[t:t + 1]]), t, 4)[1]
            sky = q[:, 3] > 99
            assert np.array_equal(seen.numpy()[~sky], q[~sky, 6]) and np.array_equal(own.numpy(), q[:, 8]) and np.array_equal(other.numpy(), q[:, 16])
    print("ages and candidate counts equal Codex's on 5 mazes")
    return mazes


def one_pass(mazes):
    torch.manual_seed(0)
    cfg = TR.load_cfg()
    model = M.M0(cfg)
    with torch.no_grad():
        for p in model.parameters():
            p.add_(torch.randn_like(p) * 0.03)
    M.FU.Sightings.apply = cpu_paths.reference
    M.Belief.forward = lambda self, x, *a, **k: (torch.zeros_like(x), None)
    M.Belief.initial = lambda self, *a, **k: None
    read = model.denoiser.record_read                                    # full precision: this CPU emulates bf16
    model.denoiser.record_read = torch.nn.Module()
    model.denoiser.record_read.forward = lambda r: read(r.float())
    R.TARGETS = 2
    few = [replace(mazes[i], T=110) for i in (0, 1, 48, 49)]             # their first 110 steps
    facts, err, moves = R.evaluate(model.eval(), cfg, few, R.commands(cfg, mazes[2:6]))
    assert facts.shape == (4 * 2 * 81, len(R.FACTS)) and err.shape == (4 * 2 * 81, 4, 8) and np.isfinite(err).all() and np.isfinite(moves).all()
    d = lambda i: np.abs(err[:, i] - err[:, 0]).max()
    print("arms differ from own by at most:", {a: round(float(d(i)), 4) for i, a in enumerate(R.ARMS)}, "| rows", len(facts))
    assert d(1) > 0 and d(2) > 0 and d(3) > 0
    out = R.report(facts, err, moves, 4)
    print({k: v for k, v in out.items() if k != "recall"})


if __name__ == "__main__":
    decisions()
    one_pass(ages())
