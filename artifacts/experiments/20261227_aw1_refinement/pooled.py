"""Inference on identical maps, aggregated across actor initializations.

Uncertainty reflects world sampling, not the spread across an invented
population of training runs. Always inspect each fit as well.
"""

import json, sys
from pathlib import Path
import numpy as np
import decisions
from paired import estimate

H = Path(__file__).resolve().parent


def save(f, d):
    (H / (f + ".json")).write_text(json.dumps(d, indent=1, allow_nan=False, default=lambda t: t.tolist()) + "\n")


def timeline(tag):
    path = H / "run" / tag
    rows = [json.loads(r) for r in (path / "log.jsonl").read_text().splitlines()]
    loads = [json.loads(p.read_text()) for p in sorted(path.glob("restore_*.json"))]
    assert loads and {q["turn"] for q in loads} >= {0, 4}
    assert all(r["turn"] == i + 1 and r["frames"] == 25_600_000 + 1024 * (i + 1) for i, r in enumerate(rows))
    assert all(r["n"] >= 0 and r["labels"] == sum(q["n"] for q in rows[: i + 1]) for i, r in enumerate(rows))
    assert len({a["parent"] for a in loads}) == 1 and len({a["init"] for a in loads}) == 1
    stats = dict(
        tag=tag,
        parent=loads[0]["parent"],
        init=loads[0]["init"],
        updates=len(rows),
        restore=loads,
        labels=rows[-1]["labels"],
        lesson=rows[-1]["lessons"],
        tape=rows[-1]["digest"],
        memory_gib=max(q["peak"] for q in rows),
        active_seconds=sum(q["elapsed"] for q in rows),
        median_seconds=np.median([q["elapsed"] for q in rows[8:]]),
        eye_first=rows[0]["eye"],
        eye_last=rows[-1]["eye"],
        scores={},
        first=sum(q["first"] for q in rows),
    )
    for k in rows[0]["scores"]:
        early = np.stack([q["readout_grad"][k] for q in rows])
        assert np.isfinite(early).all() and np.all(early.mean(0) > 0)
        slots = stats["scores"][k] = []
        for i in range(0, len(rows), 50):
            batch = rows[i : i + 50]
            d = np.stack([s["scores"][k] for s in batch])
            weights = [q["n"] for q in batch]
            slots.append(
                dict(
                    last=batch[-1]["turn"],
                    n=sum(weights),
                    accuracy=np.average(d[:, 1], weights=weights),
                    nll=np.average(d[:, 0], weights=weights),
                    gradient=d[:, 2].mean(),
                    readout_gradient=early[i : i + len(batch)].mean(0),
                )
            )
    save(tag + "_training", stats)
    print(
        tag,
        stats["init"],
        stats["labels"],
        "peak GiB",
        round(stats["memory_gib"], 3),
        "median update",
        round(stats["median_seconds"], 2),
    )
    return rows


def decisions_pool(tags, n=144, chunks=8):
    s = []
    models = []
    base = None
    for tag in tags:
        x, m = decisions.gather(H / "run" / tag / f"panel_{n}_{chunks}", n)
        s.append(decisions.stats(x))
        del x["agent"]
        if base is None:
            base = x
        else:
            for k in base:
                np.testing.assert_array_equal(base[k], x[k])
        models.append(m)
    pooled = {k: np.mean([q[k] for q in s], 0) for k in s[0]}
    decisions.summarize("pooled", n, chunks, base, models, pooled)


def gaze_pool(tags, nt=512, ne=256):
    import look_rank as lr

    data = []
    for tag in tags:
        paper, ids, key = lr.fetch(tag, "dev", ne)
        p = dict(np.load(H / "run" / tag / f"choices_{nt}_{ne}.npz"))
        if data:
            assert ids == data[0][2]
            for k in ["episode", "t", "label"]:
                np.testing.assert_array_equal(paper[k], data[0][0][k])
        data.append((paper, p, ids, key))
    estimates = {}
    for arm in ("uniform", "predictive", "image", "intent", "intent_swap", "belief", "oracle"):
        rows = []
        for panel, policy, ids, key in data:
            target = panel["target"]
            n = len(target)
            if arm == "uniform":
                p = np.full((n, 49), 1 / 49.0)
            elif arm == "predictive":
                p = panel["predictive"].astype(float)
            elif arm == "oracle":
                p = np.eye(49)[target[:, 0].argmax(-1)]
            else:
                p = policy[arm].mean(0)
            p = p / p.sum(1, keepdims=True)
            value = lambda v: np.sum(v * p, axis=1)
            rows.append(
                dict(
                    score=value(target[:, 0]),
                    right=value(panel["accuracy"][:, 0]),
                    degraded=value(target[:, 1]),
                    detail=value(target[:, 0] - target[:, 1]),
                    shift=value(panel["logits"][:, 0].argmax(-1) != panel["logits"][:, 1].argmax(-1)),
                )
            )
        estimates[arm] = {k: np.mean([r[k] for r in rows], 0) for k in rows[0]}
    base = data[0][0]["episode"]
    output = {"agents": tags, "episodes": ne, "n": len(base), "arms": {}, "paired": {}}
    for arm, v in estimates.items():
        cluster = base % (ne // 2) if arm == "intent_swap" else base
        output["arms"][arm] = dict(zip(v, estimate(list(v.values()), cluster)))
        for ref in ("uniform", "belief", "image", "intent_swap", "predictive"):
            cluster = base % (ne // 2) if "intent_swap" in (arm, ref) else base
            output["paired"][arm + "_minus_" + ref] = dict(
                zip(v, estimate([w - estimates[ref][k] for k, w in v.items()], cluster))
            )
    for c in ["intent_minus_belief", "intent_minus_image", "intent_minus_intent_swap", "intent_minus_predictive"]:
        print(c, "change vs reference", np.round(output["paired"][c]["score"], 6))
    save("pooled_gaze_" + str(ne), output)


def live_pool(tags, n=64, scope="matched"):
    agents = {}
    for tag in tags:
        info = json.loads((H / f"{tag}_{scope}_{n}_live.json").read_text())
        for a, r in info["by_start"].items():
            agents.setdefault(a, []).append(r)
    table = {}

    def scores(d):
        assert all(len(v) == n for v in d.values())
        return dict(zip(d, estimate(list(d.values()), np.arange(n))))

    output = dict(tags=tags, n=n, arms={}, differences={})
    for a, rows in agents.items():
        assert len(rows) == len(tags)
        q = table[a] = {k: np.mean([z[k] for z in rows], axis=0) for k in rows[0]}
        output["arms"][a] = scores(q)
        print("live", a, np.round(output["arms"][a]["reward"], 3))
    for key in info["paired"]:
        a, b = key.split("_minus_")
        values = {k: table[a][k] - table[b][k] for k in table[a]}
        output["differences"][key] = scores(values)
        print(key, np.round(output["differences"][key]["reward"], 3))
    save(f"pooled_live_{scope}_{n}", output)


if __name__ == "__main__":
    which = sys.argv[1]
    tags = sys.argv[2].split(",")
    args = sys.argv[3:]
    if which == "time":
        logs = list(map(timeline, tags))
        if len(tags) > 1:
            assert len({q[-1]["lessons"] for q in logs}) == 1
            print("matching demonstration sequences, same complete tape", len({q[-1]["digest"] for q in logs}) == 1)
    if which == "decide":
        decisions_pool(tags, *map(int, args))
    if which == "gaze":
        gaze_pool(tags, *map(int, args))
    if which == "live":
        live_pool(tags, int(args[0]), args[1])
