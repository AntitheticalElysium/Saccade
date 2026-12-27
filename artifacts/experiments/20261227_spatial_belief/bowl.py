"""Does the next picture say where one is? (PLAN.md, question 1.) And what Mamba knows of where it has been (question 3): the same lives. On the processor, by Codex's tested processor version of the maze agent.

    CUDA_VISIBLE_DEVICES= python bowl.py live OUT_FOLDER CHECKPOINT MAZE [MAZE ...]      # one held-out maze after another: about two minutes each
    CUDA_VISIBLE_DEVICES= python bowl.py table OUT_FOLDER
    CUDA_VISIBLE_DEVICES= python bowl.py where OUT_FOLDER                                # question 3
"""
import copy, sys, time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.append(str(HERE.parent / "20261226_memory_review"))
AWAY, TURNED = (.25, .5, 1., 2., 4., 8.), (2.5, 5., 10., 20., 40., 80., 160.)
CASES = ["exact", "without old"] + [f"{a} m" for a in AWAY] + [f"{a} deg" for a in TURNED]
OLD, FRAMES = 64, (4, 2)                                                 # memories older than this are the old ones; frames per maze: those that show most of what was unseen for long, and any


def moved(store, before, eye, shift, angle):
    """The store as it lies for an agent that is off: its memories of rows before `before` turned around `eye` and shifted."""
    import torch
    st = copy.copy(store)
    st.point, st.eye = store.point.clone(), store.eye.clone()
    c, s = np.cos(angle), np.sin(angle)
    R, d = torch.tensor([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=torch.float32), torch.tensor([*shift, 0.], dtype=torch.float32)
    z = slice(0, before)
    st.point[:, z, :, :3] = (st.point[:, z, :, :3] - eye) @ R.T + eye + d
    st.eye[:, z] = (st.eye[:, z] - eye) @ R.T + eye + d
    return st


def live(out, number, *mazes):
    import torch
    from maze_cpu import net, DATA, J
    model, cfg, _ = net(int(number))
    z, out = np.load(J.PANEL), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        for n in map(int, mazes):
            tic, (g, j) = time.time(), z["mazes"][n]
            ep = DATA.Episode("artifacts/maze_v2", int(g), int(j), 1000, f"maze-v2:{g}:{j}")
            size = DATA.episode_fields(ep)["size"]
            w, st = J.life(model, cfg, [ep], [0, int(g), int(j)])
            DATA.shard.cache_clear()
            st.rekey(model.denoiser.place.fields, st.t)
            at = np.flatnonzero(z["cell_maze"] == n).reshape(-1, 81)
            times, label = z["cell_t"][at[:, 0]], z["cell_label"][at]
            ok = np.flatnonzero(times >= 200)
            rng = np.random.default_rng([5, n])
            most = ok[np.argsort(-(label[ok] == 4).sum(1), kind="stable")[:FRAMES[0]]]
            pick = np.r_[most, rng.permutation(np.setdiff1d(ok, most))[:FRAMES[1]]]
            print(f"maze {n} ({size}): lived in {time.time() - tic:.0f} s", flush=True)
            rows = []
            for f, i in enumerate(pick):
                t = int(times[i])
                eye, way, side = st.eye[0, t + J.P], rng.uniform(0, 2 * np.pi), rng.choice([-1, 1])
                real = w["P"].p[0, t].float()
                for c, name in enumerate(CASES):
                    s = st
                    if name == "without old":
                        s = copy.copy(st)
                        s.world = st.world.clone()
                        s.world[:, :t + J.P - OLD] = -1
                    elif name != "exact":
                        a = float(name.split()[0])
                        s = moved(st, t + J.P - OLD, eye, (a * np.cos(way), a * np.sin(way)) if name.endswith("m") else (0., 0.), np.radians(a) * side if name.endswith("deg") else 0.)
                    x = J.draw(model, cfg, w, s, t, none=False)[0]       # [8 noise levels, 81, 16], the same noise for every case
                    rows.append(np.stack([np.full(81, n), np.full(81, t), np.full(81, f < FRAMES[0]), label[i], np.full(81, c), (x - real).square().mean((0, -1)).numpy(), (x[0] - real).square().mean(-1).numpy()], 1))
                print(f"  frame {t}: {time.time() - tic:.0f} s", flush=True)
            np.savez_compressed(out / f"maze-{n:02d}.npz", rows=np.concatenate(rows).astype(np.float32), size=size, after=w["after"][0].float().numpy().astype(np.float16),
                                look=w["P"].p[0].float().numpy().astype(np.float16), geometry=w["c"]["position"][0].numpy(), felt=w["c"]["felt"][0].numpy())


def ci(a, b, draws=4000):
    """sum a / sum b over mazes, with its 95% interval (whole mazes drawn again)."""
    i = np.random.default_rng(0).integers(len(a), size=(draws, len(a)))
    return a.sum() / b.sum(), *np.percentile(a[i].sum(1) / b[i].sum(1), [2.5, 97.5])


def table(out):
    r = np.concatenate([np.load(p)["rows"] for p in sorted(Path(out).glob("maze-*.npz"))])
    ids = np.unique(r[:, 0])
    print(f"{len(ids)} mazes. Error of the next picture against the exact place's, in %; and what being off costs, as a share of what losing the old memories costs")
    for label, some in (("cells unseen for 65 steps or more, in the frames that show most of them", lambda q: (q[:, 3] == 4) & (q[:, 2] == 1)), ("the whole picture, any frame", lambda q: q[:, 2] == 0),
                        ("the whole picture, frames that show most of what was unseen for long", lambda q: q[:, 2] == 1)):
        q = r[some(r)]
        of = lambda c: np.array([q[(q[:, 0] == i) & (q[:, 4] == c), 5].sum() for i in ids])
        base, lost = of(0), of(1)
        print(f"\n{label} ({int((q[:, 4] == 0).sum())} cells)")
        for c, name in enumerate(CASES):
            e, s = ci(of(c), base), ci(of(c) - base, lost - base)
            print(f"  {name:12s} {100 * (e[0] - 1):7.1f} [{100 * (e[1] - 1):6.1f}, {100 * (e[2] - 1):6.1f}]      {100 * s[0]:6.0f} [{100 * s[1]:4.0f}, {100 * s[2]:4.0f}]")
    print("\nFrame by frame: from this far off, how often does going half-way back lower the error, and by how much of it (whole picture; frames that show most of what was unseen for long / any frame)")
    whole = {}
    for row in r:
        whole.setdefault((row[2], row[0], row[1]), np.zeros(len(CASES)))[int(row[4])] += row[5]
    for names, first in ((AWAY, 2), (TURNED, 2 + len(AWAY))):
        for k, a in enumerate(names):
            line = []
            for kind in (1, 0):
                v = [(m, e[first + k], e[first + k - 1] if k else e[0]) for (q, m, _), e in whole.items() if q == kind]
                win = np.array([[m, x > y] for m, x, y in v])
                w = np.array([win[win[:, 0] == i, 1].sum() for i in ids]), np.array([(win[:, 0] == i).sum() for i in ids])
                p = ci(*w)
                line.append(f"{100 * p[0]:4.0f}% [{100 * p[1]:3.0f}, {100 * p[2]:3.0f}]  {100 * (sum(x for _, x, _ in v) / sum(y for _, _, y in v) - 1):5.1f}%")
            print(f"  from {CASES[first + k]:8s} to {CASES[first + k - 1] if k else 'exact':8s}  " + "      ".join(line))


if __name__ == "__main__":
    {"live": live, "table": table}[sys.argv[1]](*sys.argv[2:]) if sys.argv[1] != "where" else __import__("where").main(sys.argv[2])
