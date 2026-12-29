"""Independently check exposures, starts, guard noise, and the predeclared gradient observations."""

from pathlib import Path
from collections import Counter
import hashlib, json, sys, numpy as np, math
from score29 import HERE, RUN, write, digest


def audit(config, tag, agents):
    requested = json.loads((HERE / config).read_text())
    spec = requested["spec"]
    summary = {}
    orders = set()
    for agent in agents:
        root = RUN / (requested["label"] + "-" + agent)
        instruction = json.loads((root / "recipe.json").read_text())
        identity = instruction["signature"]
        order = instruction["order"]
        assert identity["plan"] == spec
        assert identity["arm"]["name"] == agent
        assert all(digest(HERE / f) == key for f, key in identity["code"].items())
        assert len(order) == spec["groups"] and all(len(g) == spec["batch"] for g in order)
        games = [tuple(item) for group in order for item in group]
        complete = {
            (g, j, mode, 28439) for g in spec["shards"] for j in range(24) for mode in spec["conditions"]
        }
        assert set(games) == complete and max(Counter(games).values()) == 1
        orders.add(hashlib.sha256(json.dumps(order).encode()).hexdigest())
        rows = json.loads((root / "trace.json").read_text())
        assert len(rows) == spec["groups"]
        members = spec["frames"] * spec["batch"]
        for i, x in enumerate(rows):
            assert x["group"] == i + 1 and x["frames"] == members * (i + 1)
            assert x["updates"] == (i + 1) * (spec["frames"] // spec["length"])
            assert np.isfinite(list(x["loss"].values())).all()
        credits = [q for r in rows for q in r["credits"]]
        signals = {}
        for field in credits[0]["flow"] if credits else []:
            keep = [a["flow"][field] for a in credits if a["flow"][field] is not None]
            use = [a for a in keep if min(a[:2]) > 1.0e-12]
            if not use:
                continue
            u, v, d, cos = np.asarray(use).T
            assert np.allclose(cos, d / u / v, atol=2.0e-5)
            signals[field] = dict(
                valid=len(use),
                tested=len(keep),
                positive=int((cos > 0).sum()),
                mean=float(cos.mean()),
                median=float(np.median(cos)),
                q=np.percentile(cos, [10, 90]),
                per_block=[
                    [int(a["at"]), round(a["flow"][field][-1], 5)]
                    for a in credits
                    if a["flow"][field] is not None
                ],
                scales=[float(np.median(x)) for x in (u, v)],
            )

        def average(block):
            return {k: float(np.mean([line["loss"][k] for line in block])) for k in block[0]["loss"]}

        thirds = np.array_split(rows, 3)
        summary[agent] = dict(
            checkpoint=digest(root / "latest.pt"),
            count=len(games),
            maps=len({g[:2] for g in games}),
            total_seconds=sum(r["seconds"] for r in rows),
            peak=max(r["peak"] for r in rows),
            frames=rows[-1]["frames"],
            updates=rows[-1]["updates"],
            by_third=[average(b) for b in thirds],
            initial=rows[0]["first"],
            gradients=signals,
        )
        print(
            agent,
            summary[agent]["frames"],
            round(summary[agent]["total_seconds"] / 60, 1),
            round(summary[agent]["peak"] / 1.0e9, 3),
            {n: (a["positive"], a["valid"], round(a["median"], 3)) for n, a in signals.items()},
        )
    assert len(orders) == 1
    same = ["joint", "motion", "local", "neither", "scene", "direct"]
    if all(k in summary for k in same):
        for k in ("g1", "tsp", "reward", "reward_forecast", "field", "scale"):
            values = [summary[a]["initial"][k] for a in same]
            assert max(values) == min(values), (k, values)
    write("audit_" + tag, dict(agents=summary, order=orders.pop(), plan=spec))


if __name__ == "__main__":
    audit(*sys.argv[1:3], sys.argv[3].split(","))
