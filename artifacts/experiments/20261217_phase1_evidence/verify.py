"""NumPy-only arithmetic checks from paired per-site summaries. No checkpoint, simulator, network or CUDA."""

import numpy as np
from pathlib import Path
import json
import hashlib

ROOT = Path(__file__).resolve().parent


def read(tag):
    return json.loads((ROOT / (tag + ".json")).read_text())


def main():
    path = ROOT / "paired.npz"
    full = dict(np.load(path, allow_pickle=False))
    donors = np.load(ROOT / "donors.npz")
    report = read("effects")
    quality = read("quality")
    count = 0
    for stable in [False, True]:
        prefix = "stable_" if stable else "changed_"
        d = {k[len(prefix) :]: v for k, v in full.items() if k.startswith(prefix)}
        rows = donors["stable"] == stable
        stats = {}
        for field in ("alpha", "old_only", "mixed", "pre_fraction"):
            v = donors[field][rows]
            if field == "pre_fraction":
                v = v * donors["alpha"][rows]
            stats[field] = np.bincount(donors["site"][rows].astype(int), weights=v, minlength=566)[d["j"]]
        np.testing.assert_allclose(stats["alpha"], (d["n"] > 0).astype(float))
        np.testing.assert_array_equal(stats["old_only"], d["n_A"])
        np.testing.assert_array_equal(stats["mixed"], d["n_B"])
        np.testing.assert_allclose(stats["pre_fraction"], d["old_total"], atol=1e-7)
        for key in [k[:-5] for k in d if k.endswith("_hard")]:
            v = d[key + "_hard"]
            assert v.shape[1] == 33
            np.testing.assert_allclose((v[:, :32] == d["truth"][:, None]).mean(1), d[key + "_hit"])
            np.testing.assert_allclose((v[:, :32] == d["old"][:, None]).mean(1), d[key + "_old"])
            np.testing.assert_array_equal(v[:, 32] == d["truth"], d[key + "_same"])
            np.testing.assert_allclose(
                (d[key + "_early"][:, :32] == d["truth"][:, None]).mean(1), d[key + "_first"]
            )
        if not stable:
            np.testing.assert_array_equal(d["repeat_hard"], d["F_hard"])
            assert not np.intersect1d(d["episode"][d["second"] == 1], d["episode"][d["second"] == 0]).size
            assert (d["probe_original"][d["second"] == 0] == d["truth"][d["second"] == 0]).sum() == 256
            assert len(set(d["j"])) == 566
        for j, name in enumerate(["primary", "separate"]):
            tag = ("stable_" if stable else "") + name
            k = d["second"] == j
            ids, inv = np.unique(d["episode"][k], return_inverse=True)
            inv = inv.flatten()
            n = len(ids)
            take = np.random.default_rng(171228).integers(n, size=(10000, n))
            # Aggregate the site proportions in each game's bootstrap replicate.
            weights = np.bincount(
                (take + np.arange(len(take))[:, None] * n).ravel(), minlength=len(take) * n
            ).reshape(len(take), n)
            den = weights @ np.bincount(inv)
            assert int(k.sum()) == quality[tag]["n"]
            for field, v in report[tag].items():
                if field == "switch":
                    continue
                cur = {
                    key[: -len(field) - 1]: a[k].astype(float)
                    for key, a in d.items()
                    if key.endswith("_" + field)
                }
                a, b, c, f = cur["A"], cur["B"], cur["AB"], cur["F"]
                pairs = {key: (u, f) for key, u in cur.items()}
                pairs.update(
                    A_marginal=((a + c) / 2, (b + f) / 2),
                    B_marginal=((b + c) / 2, (a + f) / 2),
                    interaction=(c - a, b - f),
                    A_vs_B=(a, b),
                )
                if "table_B" in cur:
                    pairs["B_on_table"] = (
                        (cur["table_AB"] + cur["table_B"]) / 2,
                        (cur["table"] + cur["table_A"]) / 2,
                    )
                    pairs["A_on_table"] = (
                        (cur["table_AB"] + cur["table_A"]) / 2,
                        (cur["table"] + cur["table_B"]) / 2,
                    )
                errors = []
                for tr, q in v.items():
                    if tr in pairs:
                        left, right = pairs[tr]
                    else:
                        lft, rgt = tr.split("_vs_")
                        left, right = cur[lft], cur[rgt]
                    assert q["games"] == n and q["n"] == len(left)
                    np.testing.assert_allclose(
                        [left.mean(), right.mean(), (left - right).mean()],
                        [q["mean"], q["reference"], q["difference"]],
                        atol=1e-10,
                        err_msg=tag + field + tr,
                    )
                    errors.append(np.bincount(inv, weights=left - right))
                    count += 1
                distribution = (weights @ np.stack(errors, 1)) / den[:, None]
                quantiles = np.quantile(distribution, [0.025, 0.975, 0.05 / 6, 1 - 0.05 / 6], axis=0)
                np.testing.assert_allclose(
                    quantiles.T, np.array([row["ci95"] + row["ci_family"] for row in v.values()]), atol=1e-9
                )
    print("Verified", count, "paired estimates, both sets of intervals, coverage and all target classes.")
    print("SHA256", hashlib.sha256(path.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
