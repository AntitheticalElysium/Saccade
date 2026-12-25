"""Recreate the exact exposure and sampling schedule using saved reset sequences and audited actions."""

from archive import ROOT, DATA, SRC, HISTORY, RUN, save, NATIVE
import numpy as np
import json
import yaml

CHOICES = {"cow": [1, 2, 3, 4, 6, 8], "drink": [1, 2, 3, 4], "plant": [1, 2, 4, 6, 8]}


def label(g):
    return dict(np.load((RUN if 5 <= g <= 8 else HISTORY / "run") / f"logged{g}.npz"))


def events(g):
    z = dict(np.load(DATA / f"meta{g}.npz"))
    lab = label(g)
    rules = json.loads((DATA / f"batch{g}.json").read_text())["rules"]
    out = {}
    for j in range(24):
        w = g * 24 + j
        L = int(z["length"][j])
        start = np.maximum.accumulate(np.where(z["first"][j, :L], np.arange(L), 0))
        sleep = z["sleeping"][j, :L]
        avail = (np.arange(L) - start >= 8) & z["anchor"][j, :L] & ~z["done"][j, :L] & ~z["final"][j, :L]
        onset = sleep & ~np.roll(sleep, 1)
        fields = {
            name: np.zeros(L, int)
            for name in [
                "strict",
                "different",
                "counter_change",
                "from_other",
                "drink",
                "cow",
                "plant",
                "dose",
            ]
        }
        stats = dict(
            first=z["first"][j, :L],
            onset=onset,
            usable=avail,
            static=(z["delta"][j, :L] == 0).all(1),
            sleep=sleep,
            **fields,
        )
        proof = []
        for tag, opts in CHOICES.items():
            val = rules[j].get(
                dict(cow="cow_food", plant="plant_food", drink="water_drink")[tag], NATIVE[tag]
            )
            pre = lab["raw" if tag == "drink" else "food"][j]
            change = lab["d" if tag == "drink" else "f"][j]
            examples = []
            current = -1
            for k in np.flatnonzero(lab[tag][j] & ~lab["dead"][j]):
                t = lab["time"][j, k]
                post = t + 1
                life = z["life"][j, t]
                if life != current:
                    current = life
                    own = np.ones(len(opts), bool)
                space = 9 - int(pre[k])
                amt = change[k]
                assert amt == min(space, val)
                identical = np.minimum(opts, space) == amt
                if amt > 0:
                    stats["counter_change"][post] = 1
                if z["variant"][j]:
                    stats["dose"][post] = 1
                    if amt != min(space, NATIVE[tag]):
                        stats["different"][post] = 1
                    past = [
                        v
                        for v, prior_life, xy in examples
                        if prior_life < life and (xy != lab["face"][j, k]).any()
                    ]
                    if past and np.ptp(np.minimum(opts, space)[own]) > 0:
                        stats["strict"][post] = 1
                        stats[tag][post] = 1
                        stats["from_other"][post] = int(amt != min(space, NATIVE[tag]))
                        proof.append((t, past[-1], tag, len(past)))
                if identical.sum() == 1:
                    examples.append((t, life, lab["face"][j, k]))
                own &= identical
        out[w] = stats, proof
    return out


def main():
    cfg = yaml.safe_load((SRC / "config.yaml").read_text())
    info = {}
    for g in [0, 1, 2, 3, 5, 6, 7, 8, 9, 10, 11, 12]:
        info.update(events(g))
    rows = []
    for w in range(216, 312):
        z = dict(np.load(SRC / "run" / f"test_{w}.npz"))
        for t, src, tag, num in info[w][1]:
            r = np.where((z["c_t"] == t) & (z["c_source"] == src) & (z["c_tag"] == tag))[0]
            assert len(r) == 1
            rows.append([w, int(t), int(src), int(num)])
    assert len(rows) == 752
    np.save(ROOT / "run" / "opportunities.npy", np.array(rows))
    dc = cfg["data"]
    queue = list(
        np.random.default_rng([dc["order_seed"], 0]).permutation(
            [g * 24 + j for g in dc["train_batches"] for j in range(24)]
        )
    )
    log = {v["k"]: v for v in map(json.loads, (SRC / "run/log_final.jsonl").read_text().splitlines())}
    loc = np.zeros(8, int)
    w = [queue.pop(0) for _ in range(8)]
    results = []
    for k in range(1800):
        batch = []
        acc = {}
        boot = np.random.default_rng([1, 15625 + k]).choice(8, 2, replace=False)
        for i in range(8):
            if loc[i] + 64 > len(info[w[i]][0]["first"]):
                w[i] = queue.pop(0)
                loc[i] = 0
            z = info[w[i]][0]
            t = np.arange(loc[i], loc[i] + 64)
            loc[i] += 64
            for key, v in z.items():
                acc[key] = acc.get(key, 0) + int(v[t].sum())
            acc["detached"] = acc.get("detached", 0) + int(z["strict"][t[0]])
            acc["simple_flow"] = acc.get("simple_flow", 0) + int(i not in boot) * int(
                z["strict"][t[1:]].sum()
            )
            acc["novel_flow"] = acc.get("novel_flow", 0) + int(i not in boot) * int(
                z["from_other"][t[1:]].sum()
            )
            batch.extend([(w[i], j) for j in t if z["usable"][j]])
        if k in log:
            assert w == log[k]["worlds"] and log[k]["frames"] == (k + 1) * 512
        rng = np.random.default_rng([dc["order_seed"], k])
        pick = [batch[j] for j in rng.choice(len(batch), 12, replace=len(batch) < 12)]
        for key in ["onset", "sleep", "static", "strict", "from_other"]:
            acc["reader_" + key] = int(sum(info[who][0][key][t] for who, t in pick))
        results.append(acc)
    results = {k: np.array([row[k] for row in results]) for k in results[0]}
    np.savez_compressed(ROOT / "updates.npz", **results)
    ans = {}
    for k in [50, 100, 240, 600, 1200, 1800]:
        ans[k] = {f: int(v[:k].sum()) for f, v in results.items()}
        ans[k]["steps_with_strict"] = int((results["strict"][:k] > 0).sum())
        ans[k]["frames"] = k * 512
        ans[k]["reader_targets"] = k * 12
    save("exposure", ans)
    print("matched world schedules", len(log), len(queue))
    print(ans[100], ans[1800])


if __name__ == "__main__":
    main()
