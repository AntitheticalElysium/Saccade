"""Evaluation only. Test whether first stops are concentrated after real terrain changes."""

import json
from collections import Counter
import numpy as np
from saccade import train as T, data as D
from .stats import P, OUT, ORDER
from .audit import load_files
from .core import B, old


def main(follow=False):
    x = P.stack(sorted((OUT / "contrast").glob("dream_*.npz")) if follow else load_files(True))
    spec = json.load(open(B.BANK / "panels.json"))["panels"]
    episodes = D.load_split(T.load_cfg())
    truth = {}
    for panel in P.PANELS:
        split = spec[panel]["split"]
        pos, view, offset = old.P.raw_labels(split)
        eps = {e.key: e for e in episodes[split]}
        items = sorted(
            spec[panel]["items"][:32] if panel == "ordinary" else spec[panel]["items"],
            key=lambda e: e["length"],
        )
        for first in range(0, len(items), 4):
            rows = items[first : first + 4]
            warm = 128 if panel == "ordinary" else min(r["length"] for r in rows) - 32
            for r in rows:
                e = eps[r["key"]]
                o = offset[e.shard, e.slot] + warm - 1
                t = o + np.arange(32)
                d = pos[t + 1].astype(int) - pos[t].astype(int)
                oldloc = pos[t + 1].astype(int) - pos[t - 1].astype(int)
                now = view[t, 31 + d[:, 0] * 9 + d[:, 1]]
                prior = view[t - 1, 31 + oldloc[:, 0] * 9 + oldloc[:, 1]]
                before = D.episode_fields(e)["actions_taken"][warm - 2 : warm + 30].numpy().astype(int)
                # Identify last change since the branch at the place about to be entered.
                age = np.full(32, -1)
                for i in range(32):
                    if not d[i].any():
                        continue
                    tt = t[: i + 1]
                    delta = pos[t[i] + 1].astype(int) - pos[tt].astype(int)
                    ok = (np.abs(delta) <= np.array([3, 4])).all(1)
                    v = view[tt, (31 + delta[:, 0] * 9 + delta[:, 1]).clip(0, 62)]
                    changes = np.flatnonzero(ok[1:] & ok[:-1] & (v[1:] != v[:-1]))
                    if len(changes):
                        age[i] = i - 1 - changes[-1]
                truth[e.key] = (d, prior.astype(int), now.astype(int), before, age)
    cell = {} if follow else json.load(open(OUT / "cell_stats.json"))
    report = {}
    for name in (*ORDER, "lesion") if follow else ORDER:
        rows = []
        for ix in P.trajectories(x, (x["driver"] == name) & (x["policy"] == "sample")):
            ep = x["episode"][ix[0]]
            seed = int(x["seed"][ix[0]])
            step = x["step"][ix]
            delta, prior, now, prev, age = truth[ep]
            assert np.array_equal(x["actual"][ix], delta)
            diff = (delta != step).any(1)
            for i in range(32):
                if delta[i].any():
                    changed = bool(i > 0 and prior[i] != now[i] and not delta[i - 1].any())
                    rows.append(
                        dict(
                            ep=str(ep),
                            panel=str(x["panel"][ix[0]]),
                            seed=seed,
                            h=i + 1,
                            first_stop=bool(not step[i].any()),
                            changed=changed,
                            prior=int(prior[i]),
                            now=int(now[i]),
                            prev_action=int(prev[i]),
                            age=int(age[i]),
                        )
                    )
                if diff[i]:
                    break
        summary = {}
        for h in (15, 32):
            samples = [r for r in rows if r["h"] <= h]
            misses = [r for r in samples if r["first_stop"]]
            changed = [r for r in samples if r["changed"]]
            ordinary = [r for r in misses if r["panel"] == "ordinary"]
            seen = []
            if name in cell:
                for r in ordinary:
                    hit = next(
                        t
                        for t in cell[name]["details"]
                        if t["ep"] == r["ep"] and t["h"] == r["h"] and t["seed"] == r["seed"]
                    )
                    r["reader"] = hit["classes"][0]
                    seen.append(r)
            summary[h] = dict(
                moves=len(samples),
                stops=len(misses),
                changed=len(changed),
                stopped_on_changed=sum(r["changed"] for r in misses),
                previously_changed=sum(r["age"] >= 0 for r in misses),
                after_do=sum(r["prev_action"] == 5 for r in misses),
                changed_pairs=Counter(f"{r['prior']}>{r['now']}" for r in misses if r["changed"]),
                ordinary=len(ordinary),
                ordinary_changed=sum(r["changed"] for r in ordinary),
                read_prior_class=sum(r["changed"] and r["reader"] == r["prior"] for r in seen),
            )
        report[name] = dict(summary=summary, first_stops=[r for r in rows if r["first_stop"]])
        print(name, summary)
    P.dump(OUT / ("followup_changes.json" if follow else "changed_terrain.json"), report)


if __name__ == "__main__":
    import sys

    main("--follow" in sys.argv)
