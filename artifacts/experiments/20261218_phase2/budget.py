"""Estimate evaluation memory and launch counts without interrogating the test predictions."""

from cohorts import lane, inventory, select, np
from layout import SLOT, ROOT
from concurrent.futures import ProcessPoolExecutor
import json


def size(w):
    z = lane(*divmod(w, 24))
    d, k = inventory(z)
    sel = select(z, d, k, 11032029 + w)
    total = np.bincount(d["a"][:, SLOT].ravel(), minlength=len(d["src"]))[d["a"][:, SLOT]].sum(1)
    past = d["amount"][:, SLOT].sum(1)
    present = [int(past[t]) for tag in sel if tag not in ["pair", "matched"] for t, _ in sel[tag]]
    recall = [int(total[t] + total[u]) for tag in ["pair", "matched"] for t, c, u, s in sel[tag]]
    return dict(world=w, p=present, b=recall, groups={key: len(val) for key, val in sel.items()})


if __name__ == "__main__":
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows = list(pool.map(size, range(96, 216)))
    (ROOT / "run" / "load.json").write_text(json.dumps(rows))
    for key in ["p", "b"]:
        v = np.concatenate([r[key] for r in rows])
        print(key, len(v), np.percentile(v, [0, 25, 50, 75, 90, 95, 99, 100]), v.sum())
    print({k: sum(r["groups"][k] for r in rows[24:]) for k in rows[0]["groups"]})
