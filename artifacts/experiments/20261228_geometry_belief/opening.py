"""Opportunity census for a causal change of one interior barrier, prior to any scoring."""

from pathlib import Path
from collections import deque
import numpy as np, json, sys, time

from survey import RAW, OUT, turn
from survey import ray_evidence

HERE = Path(__file__).resolve().parent
HOME = OUT / "opening"
HOME.mkdir(exist_ok=True)


def cost(p, a, b):
    h = len(p)
    q = deque([(a, 0)])
    known = {a}
    while q:
        (x, y), d = q.popleft()
        if (x, y) == b:
            return d
        for r, s in [(1, 0), (-1, 0), (0, 1), (0, -1)]:
            u, v = x + r, y + s
            if 0 <= u < h and 0 <= v < h and p[v, u] and (u, v) not in known:
                known.add((u, v))
                q.append(((u, v), d + 1))
    return -1


def options(layout):
    h = len(layout)
    for y, x in zip(*np.where(layout == 0)):
        if not (0 < x < h - 1 and 0 < y < h - 1):
            continue
        for dx, dy in [(1, 0), (0, 1)]:
            a, b = (int(x - dx), int(y - dy)), (int(x + dx), int(y + dy))
            if layout[a[1], a[0]] and layout[b[1], b[0]]:
                before = cost(layout, a, b)
                if before < 4:
                    continue
                p = layout.copy()
                p[y, x] = 1
                assert cost(p, a, b) == 2
                yield int(x), int(y), a, b, before
                break


def census(raw, g, j):
    read = lambda x: raw[f"{j}_{x}"]
    layout = read("layout")
    size = len(layout)
    xyz = read("cam")
    rot = read("rot").reshape(-1, 3, 3)
    observed = read("depth").reshape(-1, 81)
    px = (7 * np.arange(9) + 3.5 - 32) / (32 / np.tan(np.radians(40)))
    light = np.stack([np.tile(px, 9), -np.repeat(px, 9), -np.ones(81)], -1)
    direction = np.einsum("fij,pj->fpi", rot, light)
    point = xyz[:, None] + direction * observed[..., None]
    # Use the first hit just inside the candidate wall as a sighting proxy.
    front = point[..., :2] + 0.015 * direction[..., :2]
    active = (point[..., 2] > 0.08) & (point[..., 2] < 1.57)
    answer = []
    for x, y, a, b, d in options(layout):
        mid = np.array([x, y]) * 2 + 1 - size
        close = (abs(xyz[:, :2] - mid) - 1.0).clip(min=0.0)
        clearance = np.linalg.norm(close, axis=-1)
        collision = np.flatnonzero(clearance < 0.55)
        deadline = int(collision[0] if len(collision) else len(clearance))
        if deadline < 72:
            continue
        area = ((abs(front - mid) < 1.001).all(-1) & active).sum(1)
        # Label candidates using prior and return images. No model state or outcome.
        visits = np.flatnonzero(area[:deadline] > 0)
        if len(visits) < 2:
            continue
        for margin, index in zip(np.diff(visits), range(1, len(visits))):
            if margin < 68:
                continue
            t = int(visits[index])
            previous = int(visits[index - 1])
            prior = int(area[: previous + 1].max())
            if prior < 2:
                continue
            early = int(area[t : min(t + 3, deadline)].max())
            candidate = dict(
                g=g,
                j=j,
                x=x,
                y=y,
                ends=[a, b],
                before=d,
                after=2,
                prior=prior,
                early=early,
                until=t,
                previous=previous,
                clearance=float(clearance[: t + 1].min()),
                size=size,
            )
            candidate["quality"] = float(min(early, 8) * min(prior, 8) * np.sqrt(min(margin, 200) / 80.0))
            answer.append(candidate)
    return sorted(answer, key=lambda c: (-c["quality"], c["until"], c["y"], c["x"]))


def run(groups):
    table = {}
    tic = time.monotonic()
    for g in groups:
        with np.load(RAW / f"raw-{g:05d}.npz") as data:
            for j in range(24):
                v = census(data, g, j)
                if v:
                    table[f"{g}-{j}"] = v
        print(g, len(table), round(time.monotonic() - tic, 1), flush=True)
    return table


if __name__ == "__main__":
    d = run([10, 2, 3, 4, 5])
    a = {k: v[0] for k, v in d.items()}
    for name, group in [("train", [10]), ("dev", [2, 3, 4, 5])]:
        examples = [v for v in a.values() if v["g"] in group]
        print(name, len(examples), sum(x["size"] == 9 for x in examples))
        for k in ("prior", "early", "until", "quality"):
            print(k, np.round(np.quantile([x[k] for x in examples], [0, 0.25, 0.5, 0.75, 1]), 2))
    (HERE / "opening_census.json").write_text(json.dumps(a, indent=1) + "\n")
    (HOME / "opportunities.json").write_text(json.dumps(d) + "\n")
