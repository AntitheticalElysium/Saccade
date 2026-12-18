"""Describe test opportunities regardless of panel selection. Independent of reader predictions."""

from concurrent.futures import ProcessPoolExecutor
from cohorts import lane, inventory, ROOT, eligible, np
import json


def inspect(w):
    z = lane(*divmod(w, 24))
    d, k = inventory(z)
    active = z["anchor"] & ~z["done"] & ~z["final"] & (np.arange(z["n"]) - d["first"] >= 8)
    avail = eligible(z, d) & k["clear"]
    rows = avail & k["witness"]
    obstruction = avail & k["stable"] & k["occluded"]
    keys = np.stack([d["id"][rows], k["boundary"][rows]], 1)
    first = (z["life"] == 1)[:, None]
    return dict(
        world=w,
        active=int(active.sum()),
        eligible_clear_return_steps=int(avail.any(1).sum()),
        clear=int((active[:, None] & k["clear"]).sum()),
        returns=int(avail.sum()),
        witnessed=int(rows.sum()),
        first_life=int((first & rows).sum()),
        distinct_changes=len(np.unique(keys, axis=0)),
        cross=int((rows & k["across"]).sum()),
        stable=int((avail & k["stable"]).sum()),
        covered_last_time_stable=int(obstruction.sum()),
        covered_last_time_changed=int((rows & k["occluded"]).sum()),
        covered_last_time_obscure=int((avail & k["never"]).sum()),
        new_unwitnessed=int((avail & k["unseenchange"]).sum()),
        once=int((rows & k["once"]).sum()),
    )


if __name__ == "__main__":
    with ProcessPoolExecutor(3) as pool:
        table = list(pool.map(inspect, range(120, 216)))
    totals = {q: sum(x[q] for x in table) for q in table[0] if q != "world"}
    print(totals)
    assert totals["returns"] == sum(
        totals[key] for key in ["witnessed", "stable", "covered_last_time_obscure", "new_unwitnessed"]
    )
    (ROOT / "prevalence.json").write_text(json.dumps(dict(totals=totals, worlds=table), indent=1) + "\n")
