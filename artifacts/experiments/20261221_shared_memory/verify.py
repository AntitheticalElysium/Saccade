"""Verify the pairing, chronological eligibility, numerical contrasts and experimental lineage."""

from pathlib import Path
from collections import Counter
import numpy as np, hashlib, json, sys

R = Path(__file__).resolve().parent
C = R / "run"


def read(k):
    return json.loads((R / (k + ".json")).read_text())


def digest(f):
    with f.open("rb") as s:
        return hashlib.file_digest(s, "sha256").hexdigest()


def main():
    counts = {}
    for name in (
        "screen",
        "repeat",
        "transfer",
        "confirmation_alt",
        "confirmation_dev",
        "old",
        "revised",
        "factor",
    ):
        summary = read(name)["metrics"]
        n = 0
        with np.load(R / (name + ".npz")) as p:
            for arm, s in summary.items():
                for key, q in s.items():
                    for group, item in q.items():
                        x = p[arm + "__" + key + "__" + group]
                        assert x.shape == (96, 2) and np.isfinite(x).all()
                        y, b = x.sum(0, dtype=float)
                        assert abs(y / b - item["mean"]) < 1.0e-8 and int(b) == item["n"]
                        assert abs(np.mean(item["seeds"]) - item["mean"]) < 1.0e-8
                        n += 1
        counts[name] = n
    manifest = read("balanced_manifest")
    a, b = [set(v["hashes"]) for v in (manifest["test"][0], read("fresh_manifest")[0])]
    assert not a & b and len(a) == len(b) == 24
    source = Path.home() / ".cache/saccade_runs/20261220_law_demand/data"
    allmaps = set()
    for d in [source, source.parent.parent / "20261218_request_context/data"]:
        for f in d.glob("batch*.json"):
            allmaps.update(json.loads(f.read_text())["hashes"])
    assert not (a | b) & allmaps
    for trials in [manifest["test"], read("fresh_manifest")]:
        for m in trials:
            assert m["hashes"] == trials[0]["hashes"] and m["eps"] == trials[0]["eps"]
            assert m["steps"] == 48000
        for i in range(24):
            assert trials[2]["rules"][i]["zombie_damage"] != 2 and trials[3]["rules"][i] == {
                **trials[1]["rules"][i],
                **trials[2]["rules"][i],
            }
    cnt = 0
    old = []
    new = []
    groups = [Counter(), Counter()]
    for tag, x in manifest["train"].items():
        m = json.load(open(source / f"batch{tag}.json"))
        for idx, (q, r, e) in enumerate(zip(m["rules"], x, m["eps"])):
            d = lambda s: s.get("zombie_damage", 2)
            clocks = lambda s: {k: v for k, v in s.items() if k != "zombie_damage"}
            assert clocks(q) == clocks(r)
            old.append((e, d(q)))
            new.append((e, d(r)))
            assert (idx in manifest["lanes"][tag]) == (q != r)
            cnt += int(q != r)
            for p, l in enumerate([q, r]):
                groups[p][str((bool(clocks(l)), d(l) != 2))] += 1
    assert cnt == 86 and len(old) == 216 and Counter(old) == Counter(new)
    d = read("balance")
    n = 0
    paired = np.load(R / "balance.npz")
    for panel, values in d.items():
        for group, items in values.items():
            for k, row in items.items():
                q = paired[panel + "__" + group + "__" + k]
                assert abs(np.mean(row["seeds"]) - row["mean"]) < 1e-8
                assert abs(q[:, 0].sum() / q[:, 1].sum() - row["mean"]) < 1e-8
                n += 1
    counts["balance"] = n
    base = np.load(C / "prospective.npz")
    for arm in ["percept", "percept+latent"]:
        for k, postfix in [("oldgain", ""), ("newgain", "+balanced")]:
            t = base[arm + postfix].astype(float) - base["percept+none" + postfix].astype(float)
            assert t.shape == (3, 96, 2000, 2)
            for i, group in enumerate(["standard", "clocks", "damage", "both"]):
                out = t.sum(3)[:, 24 * i : 24 * (i + 1)].mean()
                assert abs(d["prospective"][arm + "_" + k][group]["mean"] - out) < 1.0e-9
    for name in ("timing", "gates"):
        p = np.load(R / (name + ".npz"))
        n = 0
        for key in p.files:
            row = read(name)
            for col in key.split("__"):
                row = row[col]
            x = p[key].sum(0)
            assert abs(x[0] / x[1] - row["mean"]) < 1.0e-8
            n += 1
        counts[name] = n
    if "--early" not in sys.argv:
        m = np.load(R / "motor_transfer.npz")
        n = 0
        for key in m.files:
            row = read("motor_transfer")
            for col in key.split("__"):
                row = row[col]
            x = m[key].sum(0)
            assert abs(x[0] / x[1] - row["mean"]) < 1.0e-8
            n += 1
        counts["motor"] = n
        v = np.load(R / "safety_samples.npz")
        assert np.array_equal(v["worlds"], np.arange(888, 984))
        for component, s in read("safety").items():
            for i, k in enumerate(["native", "all", "none", "latent", "fixed", "general", "matched"]):
                q = v[component]
                assert np.isfinite(q).all() and q.shape == (96, 5, 7)
                assert abs(s[k] - q[:, :, i].mean()) < 1.0e-8
        counts["visual"] = 21
    rng = np.random.default_rng(18505)
    weights = rng.multinomial(24, np.full(24, 1 / 24), 10000)
    gain = base["percept+latent+balanced"].astype(float) - base["percept+none+balanced"].astype(float)
    fields = gain.mean(2).reshape(3, 4, 24, 2)
    split = {}
    for i, group in enumerate(("standard", "clocks", "damage", "both", "all")):
        units = fields[:, i] if i < 4 else fields.mean(1)
        paired_gain = d["prospective"]["percept+latent_newgain"][group]
        np.testing.assert_allclose(units.sum(2).mean(1), paired_gain["seeds"], rtol=0, atol=1e-8)
        split[group] = {}
        for k, target in enumerate(("reward", "continuation")):
            val = units[:, :, k]
            split[group][target] = dict(
                mean=float(val.mean()),
                seeds=val.mean(1).tolist(),
                ci=np.quantile(weights @ val.mean(0) / 24, [0.0125, 0.9875]).tolist(),
            )
    (R / "target_split.json").write_text(json.dumps(split, indent=1) + "\n")
    counts["target_split"] = 5
    for path in ("revised", "factor"):
        raw = np.load(R / (path + "_test.npz"))
        q = read(path + "_test")
        assert len(raw.files) == 5 * len(q)
        for k in raw.files:
            *names, group = k.split("__")
            val = raw[k]
            r = q["-vs-".join(names)][group]
            assert val.shape == (3, 24) and np.isfinite(val).all()
            np.testing.assert_allclose(r["seeds"], val.mean(1), rtol=0, atol=1.0e-8)
            assert abs(val.mean() - r["mean"]) < 1e-8
            ci = np.quantile(weights @ val.mean(0) / 24, [0.0125, 0.9875])
            np.testing.assert_allclose(r["ci"], ci, rtol=0, atol=1.0e-8)
        counts[path + "_held_out"] = len(raw.files)
    with np.load(R / "factor_test.npz") as g, np.load(R / "revised_test.npz") as w:
        for condition in ("standard", "clocks", "damage", "both", "all"):

            def get(x):
                return g[x + "__" + condition]

            def paired(alt):
                return w["state__" + alt + "__" + condition]

            for a1, a2 in [
                (get("interaction"), get("gates") - paired("state+nogates")),
                (get("increment"), get("positive_vs_softmax") + paired("percept+none+balanced")),
                (get("gates"), get("positive_vs_softmax") + paired("percept+latent+balanced")),
            ]:
                np.testing.assert_allclose(a1, a2, atol=2e-8, rtol=0)
    counts["factor_consistency"] = 15
    with np.load(C / "fresh.npz") as trial:
        for tag in ("percept", "percept+latent", "percept+pooled"):
            dif = (
                (trial[tag].astype(float) - trial["percept+none"].astype(float))
                .sum(-1)
                .mean(2)
                .reshape(3, 4, 24)
            )
            stored = read("fresh_scores")[tag + "-vs-percept+none"]["total"]
            for i, k in enumerate(["standard", "clocks", "damage", "both"]):
                np.testing.assert_allclose(dif[:, i].mean(1), stored[k]["seeds"], atol=1.0e-7, rtol=1.0e-6)
    counts["initial_held_out"] = 12
    with np.load(R / "priorities.npz") as priorities:
        count = 0
        rec = read("priorities")
        names = ["uniform", *read("retention")]
        assert len(names) == 8
        for group in priorities.files:
            vals = priorities[group]
            assert vals.shape == (96, len(names) + 1)
            assert abs(vals[:, -1].sum() - rec[group]["n"]) < 1.0e-8
            for i, name in enumerate(names):
                observed = vals[:, i].sum() / vals[:, -1].sum()
                assert abs(observed - rec[group][name]["mean"]) < 1e-8
                count += 1
        counts["shared_strength"] = count
    q = read("parity")
    assert q["on_same_features"] == 0.0 and max(q["intact"] + q["cut"]) < 2e-5
    for batch, hashes in read("tapes").items():
        f = C / f"features{batch}.npy"
        if f.exists():
            assert hashlib.sha256(np.load(f, mmap_mode="r")).hexdigest() == hashes["full"]
    refs = [
        R.parent / "20261220_law_demand/run/control_1800.pt",
        R.parent / "20261218_memory_in_belief/run/final_1800.pt",
        R.parents[1] / "saccade_ap1/p1_world1/ckpt_10.pt",
    ]
    result = dict(
        summary_checks=counts,
        weights={f.name: digest(f) for f in refs},
        train_reassigned=cnt,
        groups=groups,
        new_maps=48,
        fit_files=len(list(C.glob("*.pt"))),
    )
    print(result)
    (R / "verified.json").write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    main()
