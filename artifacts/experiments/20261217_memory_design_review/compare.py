"""Paired pressure, competence and world budgets. All denominators are completed action steps."""

from .audit import EPS, ROOT, OUT, ACTIONS, save, life, summary, infer, stats
import numpy as np
import json


def run():
    data = {}
    arrays = {}
    weights = json.loads((OUT / "budget.json").read_text())
    ref = json.loads((OUT / "joint.json").read_text())
    for i, e in enumerate(EPS):
        base = {}
        first = {}
        for name, path in [
            ("standard", f"origin_{i}_0_1"),
            ("all", f"origin_{i}_1_1"),
            ("yields", f"yield_{i}_1_1"),
        ]:
            x = dict(np.load(OUT / (path + ".npz")))
            assert (x["pos"][1:] == x["after"][:-1]).all()
            n = x["dead"].sum(0)
            assert (x["check"]).all()
            width = x["dead"].shape[1]
            assert width == 128
            if name != "yields":
                v = ref["results"][f"{e}_{int(name == 'all')}_spawn"]
            else:
                stash = {}
                v = summary(x, stash)
                arrays[f"enter_{i}"] = stash["enter"]
                for k in ACTIONS:
                    v[k], arrays["yield_" + str(e) + "_" + k] = infer(x, k)
                    assert np.array_equal(first[ACTIONS[k][2]], x["law_" + ACTIONS[k][2]])
            if name == "all":
                first = {key: x["law_" + key] for key in [q[2] for q in ACTIONS.values()]}
            cumulative = life(x)
            start = (cumulative == 0).sum(0)
            # Time with an achievement already attained. Count every achievement once per physical life.
            previous = np.concatenate([np.zeros((1, width)), np.where(x["dead"][:-1], 0, x["ach"][:-1])])
            gained = x["ach"] - previous
            assert gained.min() == 0
            reached = gained.sum(0)
            activity = np.stack([1 + n, start, reached, gained[:256].sum(0), x["tree"].sum(0)], axis=1)
            arrays[name + str(e)] = activity
            if name == "standard":
                ref0 = activity
            what = ["lives", "first_steps", "unlocks", "unlocks_256", "wood_increases"]
            for j, k in enumerate(what):
                v[k + "_by_world"] = dict(
                    mean=float(activity[:, j].mean()), paired=stats(activity[:, j], ref0[:, j])
                )
            print(name, e, np.round(activity.mean(0), 2), {k: v[k]["strict"] for k in ACTIONS if k in v})
            if name != "standard":
                for k in ACTIONS:
                    if k not in v:
                        raise AssertionError(k)
            base[name] = v
        data[str(e)] = base
    combined = {}
    for name in ("all", "standard", "yields"):
        v = {}
        for k in ("lives", "first_steps", "unlocks", "unlocks_256", "wood_increases"):
            v[k] = sum(
                weights[str(e)]["time_share"] * data[str(e)][name][k + "_by_world"]["mean"] for e in EPS
            )
        if name != "standard":
            for k in ACTIONS:
                v[k] = {}
                for met in (
                    "strict",
                    "strict_worlds",
                    "events",
                    "over256",
                    "over1024",
                    "worlds_identified",
                    "bits",
                ):
                    v[k][met] = sum(data[str(e)][name][k][met] for e in EPS)
                v[k]["per1M_matched"] = sum(
                    weights[str(e)]["time_share"] * data[str(e)][name][k]["strict_per_million"] for e in EPS
                )
        combined[name] = v
    save("comparison", dict(groups=data, weighted=combined))
    np.savez_compressed(ROOT / "summary.npz", **arrays)
    print("done")


if __name__ == "__main__":
    run()
