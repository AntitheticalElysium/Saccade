"""Check invisible activation at simulation reset under both requests, including legal alternatives. CPU without rendering."""

from maze_correct import D, ST, C, Q
from cue_design import PICK, Z
from experience import get_asked
from paired import dump
import gc, ctypes, json
import numpy as np


def start(g, j, seed, size, own):
    m = C.Maze(Q.MAKE[size], seed)
    try:
        mask = sum(1 << i for i, q in enumerate(m.targets) if q.activated)
        assert own == int(m.goal)
        return mask
    finally:
        m.env.close()


def main():
    episodes = np.load(ST / "20261223_maze_judge/panel/dev.npz")["mazes"]
    pick = np.linspace(0, 119, 48).astype(int)
    report = {}
    legal = np.load(D / "legal.npz")
    trials = []
    for kind, ids in (("probe", pick), ("dev", np.arange(len(episodes)))):
        for v in ids:
            i = int(v)
            g, j = map(int, episodes[i] if kind == "dev" else (Z["g"][i], Z["j"][i]))
            with np.load(ST / f"20261223_maze_judge/raw/raw-{g:05d}.npz") as a:
                seed, size, own, touch, base = (
                    int(a[f"{j}_seed"]),
                    int(a[f"{j}_size"]),
                    int(a[f"{j}_goal"][0]),
                    int(a[f"{j}_touched"][0]),
                    int(a[f"{j}_reward"][0]),
                )
            m = start(g, j, seed, size, own)
            gc.collect()
            ctypes.CDLL(None).malloc_trim(0)
            assert int(((touch | m) >> own) & 1) == base
            if kind == "dev":
                n = {9: 3, 15: 6}[size]
                y = int(np.random.default_rng([7001, g, j]).integers(n))
                new = (y, (y + 1) % n)
            else:
                new = (int(Z["goal"][i, 0]),)
                if i in PICK:
                    new += (int(legal[f"{i}_sequence"][0]),)
            clash = [int((m >> h & 1) and not (touch >> h & 1)) for h in new]
            row = dict(kind=kind, id=i, g=g, j=j, own=own, redrawn=new, mask=m, contact=touch, conflict=clash)
            print(row, flush=True)
            trials.append(row)
    for kind in ("dev", "probe"):
        ep = [r for r in trials if r["kind"] == kind]
        report[kind] = dict(
            n=len(ep),
            any_active=sum(z["mask"] != 0 for z in ep),
            any_conflict=sum(any(z["conflict"]) for z in ep),
            conflicting=[z for z in ep if any(z["conflict"])],
        )
    dump("reset_eligibility", dict(summary=report, rows=trials))


if __name__ == "__main__":
    main()
