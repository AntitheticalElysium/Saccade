"""Same physical trajectory, alternative lawful assignments. Compare the saved maze checkpoint pair on CPU."""

import sys, os, time, gc, resource
from pathlib import Path
import numpy as np

# Avoid an occasional platform TSC migration during PyTorch ApproximateClock initialisation.
cpus = os.sched_getaffinity(0)
os.sched_setaffinity(0, {max(cpus)})
import torch

os.sched_setaffinity(0, cpus)
from paired import D, R, G
from experience import get_asked

assert os.environ["CUDA_VISIBLE_DEVICES"] == ""
np.seterr(invalid="warn", divide="warn")
ROOT = D.parents[2]
E = D.parent
A = E / "20261225_grown_together"
name = sys.argv[1]
assert name in ("new", "old")
new = name == "new"
sys.path[:0] = [
    str(A / "arm" / "maze" if new else E / "20261222_maze_3d"),
    str(A),
    str(E / "20261223_writer_review"),
]
from saccade import model as M, data as DATA, train as TR
from cpu import cpu
import judge as J

torch.set_num_threads(1)
torch.set_num_interop_threads(1)
M.FunctionalMamba3.forward = cpu
J.DEV = torch.device("cpu")
started = time.monotonic()


def go(model, cfg, g, j, i):
    ep = DATA.Episode("artifacts/maze_v2", g, j, 1000, f"maze-v2:{g}:{j}")
    f = DATA.episode_fields(ep)
    assert f["episode_id"] == ep.key and f["split"] == "dev"
    with np.load(G.parent / f"20261223_maze_judge/raw/raw-{g:05d}.npz") as z:
        goal, r, touch, clr = (z[f"{j}_{key}"] for key in ("goal", "reward", "touched", "colours"))
    n = len(clr)
    gen = np.random.default_rng([7001, g, j])
    initial = gen.integers(n)
    ask = get_asked()
    alt = ask(touch, n, initial, gen)
    alt2 = ask(touch, n, (initial + 1) % n, np.random.default_rng([7002, g, j]))
    goals = np.stack([goal, alt[0], alt2[0]]).astype(int)
    rewards = np.stack([np.r_[0, r], alt[1], alt2[1]]).astype(np.float32)
    assert np.array_equal((touch[None] >> goals[1:, :-1]) & 1, rewards[1:, 1:])
    rng = np.random.default_rng([0, g, j])
    recs = [(0, 1, t, *DATA.fixation_prior(rng, ())) for t in range(ep.T + 1)]
    c = TR.tensors(DATA.gather([ep], [recs], None), J.DEV)
    assert np.array_equal(c["reward"][0].numpy(), rewards[0])
    assert np.allclose(c["felt"][0, :, -3:].numpy(), clr[goals[0]])
    state = model.record.zero(1, J.DEV)
    parts = []
    embs = []
    for a in range(0, 1001, 256):
        s = slice(a, a + 256)
        q = model.perception(c["frames"][:, s], c["fixation"][:, s])
        _, after = model.record.scan(q.p, c["first"][:, s], state)
        state = after[:, -1].clone()
        parts.append(q.parts())
        embs.append(model.belief.percept_embed(q, after))
    embs = torch.cat(embs, 1)
    Pe = M.Percept(*(torch.cat(p, 1) for p in zip(*parts)), c["fixation"])
    c.pop("frames")
    bins = model.outcome.bin_of(torch.tensor([0.0, 1.0]))
    scores = []
    for t in range(3):
        c["felt"][0, :, -3:] = torch.from_numpy(clr[goals[t]])
        c["reward"][0] = torch.from_numpy(rewards[t])
        if new:
            before, _, _ = TR.live(model, cfg, c, Pe, embs, None, None)
        else:
            inp = model.belief.tokens(embs, *(c[k] for k in ("reward", "terminated", "action", "felt")))
            y, _ = model.belief(
                inp,
                model.belief.initial(1, J.DEV),
                c["first"].long().cumsum(1).repeat_interleave(2, 1),
                fresh=c["first"],
            )
            before = torch.cat([torch.zeros_like(y[:, :1]), y[:, 1::2]], 1)[:, :-1]
        feat = model.outcome.features(before[0], None)
        scores.append(model.outcome.bin_logp(feat)[1:, bins].numpy())
    DATA.shard.cache_clear()
    return dict(i=i, pred=np.stack(scores), y=rewards[:, 1:].astype(int), req=goals[:, :-1], touch=touch, n=n)


@torch.no_grad()
def main():
    path = (
        ROOT / ("artifacts/saccade_asking_maze" if new else "artifacts/saccade_ap1_maze") / "p1_world1/ckpt_02.pt"
    )
    z = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    cfg = z["cfg"]
    model = M.M0(cfg).eval().requires_grad_(False)
    model.load_state_dict(z["model"])
    ix = np.load(G.parent / "20261223_maze_judge/panel/dev.npz")["mazes"]
    assert len(ix) == 96
    native = np.load(G / ("maze-02-rewards" + ("" if new else "-today") + ".npz"))["rows"]
    rows = []
    for i, (g, j) in enumerate(ix):
        dest = R / f"pay_{name}_{i}.npz"
        if not dest.is_file():
            z = go(model, cfg, int(g), int(j), i)
            with dest.with_suffix(".part").open("wb") as fp:
                np.savez_compressed(fp, **z)
            dest.with_suffix(".part").replace(dest)
        y = dict(np.load(dest))
        rows.append(y)
        ref = native[native[:, 0] == i]
        np.testing.assert_array_equal(ref[:, 2], y["y"][0])
        pred = y["pred"][0, np.arange(1000), y["y"][0]]
        if i % 4 == 0:
            gc.collect()
            print(
                name,
                i,
                "abs",
                np.mean(abs(pred - ref[:, 4])),
                "sec",
                round(time.monotonic() - started, 1),
                "MB",
                resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024,
                flush=True,
            )
    np.savez_compressed(D / f"pay_{name}.npz", **{k: np.stack([x[k] for x in rows]) for k in rows[0]})
    assert not torch.cuda.is_initialized()


if __name__ == "__main__":
    main()
