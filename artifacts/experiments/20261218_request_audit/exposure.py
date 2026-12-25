"""Inventory the actual target selection, rather than just the available experience."""

from pathlib import Path
import json
import hashlib
import numpy as np
import data_dir as D
import layout
import cohorts
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

ROOT = Path(__file__).resolve().parent
layout.RUN = D.DATA


def lane(w):
    b, lane_index = divmod(w, 24)
    z = layout.lane(b, lane_index)
    d, k = layout.inventory(z)
    now = z["sleeping"]
    prior = np.roll(now, 1)
    actions = z["prev"]
    ok = (np.arange(len(actions)) - d["first"] >= 8) & z["anchor"] & ~z["done"] & ~z["final"]
    events = dict(
        still=(z["delta"] == 0).all(1),
        onset=now & ~prior,
        sleeping=now,
        wake=~now & prior,
        failed=~now & ~prior & (actions == 6),
        sleep_command=actions == 6,
        terminal=z["done"],
    )
    allowed = cohorts.eligible(z, d)
    out = {}

    def stats(tag, where):
        out[tag] = dict(
            n=int(len(where)),
            sites=int(allowed[where].sum()),
            **{name: int(q[where].sum()) for name, q in events.items()},
        )

    stats("all", np.flatnonzero(ok))
    stats("eligible", np.where(allowed.any(1))[0])
    tags = {}
    if w < 96:
        p = np.load(D.DATA / f"{b}_p.npy", mmap_mode="r")[lane_index]
        for seed in (1812, 1813):
            for epoch in [0, 1]:
                rows, order, _ = cohorts.train_rows(
                    z, d, p, 183650 + w + epoch * 2901 + (seed - 1812) * 11335
                )
                t = rows[order].reshape(6, 16)
                tags[seed, epoch] = t
                stats(f"{seed}_{epoch}_actual", t[:, :12].flatten())
                stats(f"{seed}_{epoch}_retro", t[:, 12:].flatten())
    else:
        s = cohorts.select(z, d, k, 11032029 + w)
        t = s["ordinary"][:, 0]
        stats("ordinary", t)
        stats("change", s["change"][:, 0])
    return out, tags


if __name__ == "__main__":
    worlds = [*range(96), *D.TEST]
    with ProcessPoolExecutor(3) as pool:
        info = dict(zip(worlds, pool.map(lane, worlds)))
    counts = {}
    for w, (rec, _) in info.items():
        split = "fit" if w < 96 else "test"
        for tag, v in rec.items():
            key = tag.replace("_0_", "_").replace("_1_", "_")
            counts.setdefault(split + "_" + key, Counter()).update(v)
    for seed in [1812, 1813]:
        log = json.loads((D.HERE / f"train_{seed}.json").read_text())
        sha = hashlib.sha256()
        for row in log["log"]:
            sha.update(info[row["world"]][1][seed, row["epoch"]].tobytes())
        assert sha.hexdigest() == log["exposure"]
    print(json.dumps(counts, indent=1))
    (ROOT / "exposure.json").write_text(json.dumps(counts, indent=1) + "\n")
