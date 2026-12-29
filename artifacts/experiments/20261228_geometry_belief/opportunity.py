"""How often can a later observation help a different hidden object? No network or fit."""

from pathlib import Path
import json
import numpy as np
from survey import OUT


def count(px):
    l = len(px)
    table = np.zeros((6, 3), int)
    strong = px >= 25
    for k in range(px.shape[1]):
        seen = np.flatnonzero(px[:, k])
        good = np.flatnonzero(strong[:, k])
        for x, e in zip(seen, np.r_[seen[1:], l]):
            if e <= x + 65:
                continue
            ok = good[good <= x]
            if not len(ok):
                continue
            u = ok[-1]
            later = strong[x + 65 : e].any(0)
            assert not later[k]
            for i, period in enumerate([0, 8, 16, 32, 64, 128]):
                other = strong[max(0, u - period) : u + 1].any(0)
                other[k] = False
                table[i] += [1, other.any(), (later & other).any()]
    return table


def run():
    doc = {}
    for label, shards in [("train", range(10, 20)), ("early", [20]), ("dev", [2, 3, 4, 5])]:
        q = np.stack([count(px) for g in shards for px in np.load(OUT / f"survey{g}.npz")["all_counts"]])
        doc[label] = {
            period: {
                "gaps": int(x[:, 0].sum()),
                "joint": int(x[:, 1].sum()),
                "with_later_support": int(x[:, 2].sum()),
                "worlds": int((x[:, 2] > 0).sum()),
            }
            for x, period in zip(q.transpose(1, 0, 2), [0, 8, 16, 32, 64, 128])
        }
    print(doc)
    (Path(__file__).parent / "opportunity.json").write_text(json.dumps(doc, indent=1) + "\n")


if __name__ == "__main__":
    run()
