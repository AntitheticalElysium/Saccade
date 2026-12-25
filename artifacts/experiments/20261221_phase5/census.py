"""Pre-fit opportunity counts. Outputs never enter the learner."""

from pathlib import Path
import sys, json
import numpy as np
from collections import Counter

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent / "20261218_phase2"))
import layout, cohorts

layout.RUN = here / "run" / "data"


def run():
    table = {}
    for g in range(28, 37):
        m = json.loads((layout.RUN / f"batch{g}.json").read_text())
        for j in range(24):
            x = layout.lane(g, j)
            # eligibility, truth and every event count are prefix causal
            x["n"] = 1536
            for k in x:
                if isinstance(x[k], np.ndarray):
                    x[k] = x[k][:1536]
            idx, t = layout.inventory(x)
            ok = cohorts.eligible(x, idx)
            a = m["rules"][j]
            group = ("clocks" if len(set(a) - {"zombie_damage"}) else "") + (
                "damage" if a.get("zombie_damage", 2) != 2 else ""
            )
            row = {}
            for l in (512, 768, 1024, 1536):
                cond = lambda tag: int((ok[:l] & t[tag][:l]).sum())
                mature = (x["life"][:l] > 1) & ~x["first"][:l]
                row[l] = dict(
                    frames=l,
                    transitions=int((~x["first"][:l]).sum()),
                    later=int(mature.sum()),
                    negative=int(((x["reward"][:l] < 0) & mature).sum()),
                    deaths=int(x["done"][:l].sum()),
                    revision=cond("witness"),
                    obstruction=cond("occluded"),
                    sleep=int((x["sleeping"][1:l] & ~x["sleeping"][: l - 1]).sum()),
                )
            table[g * 24 + j] = dict(group=group or "standard", eps=m["eps"][j], cnt=row)
    aggregate = {}
    for l in (512, 768, 1024, 1536):
        z = Counter()
        for v in table.values():
            z.update(v["cnt"][l])
        print(l, z)
        aggregate[l] = z
    print(Counter(x["group"] for x in table.values()))
    (here / "opportunity.json").write_text(json.dumps(dict(total=aggregate, worlds=table), indent=1) + "\n")


if __name__ == "__main__":
    run()
