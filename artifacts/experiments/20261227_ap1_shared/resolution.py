"""Specificity of the nondefault effect. This is a post-hoc partition identified at checkpoint three."""

import json, sys
import numpy as np
from forecast import D, R
from outcomes import save
from paired import ci, bootstrap, estimate
from penalty import events, KINDS


def from_sums(num, n):
    on = n > 0
    k = num[on]
    count = n[on]
    w = bootstrap(len(k))
    return dict(
        world_groups=len(k),
        n=int(count.sum()),
        positive=int((k > 0).sum()),
        effect=ci((w @ k) / (w @ count)),
        equal=ci(w @ (k / count) / len(k)),
    )


def transfer(age):
    entries = {
        label: json.load(open(D / f"specific_{label}_{age}.json"))["zombie_damage"] for label in ("new", "old")
    }
    source = entries["new"]
    others = entries["old"]
    np.testing.assert_array_equal(source["groups"], others["groups"])
    settings = np.array(source["settings"])
    any_one = (settings == 1).any(1)
    assert not (settings == 2).any()
    out = {}
    for group, m in [("all", np.ones(len(settings), bool)), ("includes_one", any_one), ("three_to_five", ~any_one)]:
        tab = out[group] = {}
        for panel in ("late_clean", "attack", "late_ordinary"):
            for target in ("actual", "nominal_odds", "signed_amount"):
                r, s = [e[panel][target] for e in (source, others)]
                np.testing.assert_array_equal(r["counts"], s["counts"])
                a = np.asarray(r["sums"])[m]
                b = np.asarray(s["sums"])[m]
                n = np.asarray(r["counts"])[m]
                a0 = {label: from_sums(num, n) for label, num in [("new", a), ("old", b), ("new_minus_old", a - b)]}
                tab[panel + "_" + target] = a0
                if panel == "late_clean" and target != "signed_amount":
                    print(
                        age,
                        group,
                        a0["new"]["world_groups"],
                        a0["new"]["n"],
                        target,
                        np.round(a0["new"]["effect"], 5),
                        "vs previous",
                        np.round(a0["new_minus_old"]["effect"], 5),
                    )
    save(f"resolution_{age}", out)


def changed(age):
    c, mag, active, case = events()
    out = {}
    for cohort in ("late", "earlier_life", "same_life_available", "no_exposure"):
        cond = out[cohort] = {}
        for sub in ("all", "from_one", "to_one", "both_high", "smaller_high", "larger_high"):
            ids = []
            partners = []
            t = 0
            for i in np.flatnonzero(active.any(1)):
                with np.load(R / f"penalty_{age}/{i:03d}.npz") as f:
                    x = f["sub"]
                    rivals = f["rivals"]
                    on = case[cohort][i, active[i]]
                    large = (rivals >= 3) & (mag[i] >= 3)
                    keep = {
                        "all": rivals > 0,
                        "from_one": (mag[i] == 1) & (rivals > 0),
                        "to_one": rivals == 1,
                        "both_high": large,
                        "smaller_high": large & (rivals < mag[i]),
                        "larger_high": large & (rivals > mag[i]),
                    }[sub]
                    if not keep.any() or not on.any():
                        continue
                    m = x[keep][:, :, on, :].mean(0)
                    ids.extend([i] * m.shape[1])
                    partners.append(m)
                    t += on.sum()
            if len(set(ids)) < 3:
                continue
            group = cond[sub] = dict(n=int(t), worlds=len(set(ids)))
            table = np.concatenate(partners, axis=1)
            assert table.shape == (len(KINDS), t, 2)
            for role, q in zip(KINDS, table):
                group[role] = dict(zip(["odds", "loss"], estimate(q.T, np.array(ids))))
            if cohort == "late":
                print(age, cohort, sub, len(set(ids)), t, *[np.round(group[k]["odds"], 4) for k in KINDS])
    save(f"changes_{age}", out)


if __name__ == "__main__":
    (transfer if sys.argv[1] == "donors" else changed)(int(sys.argv[2]))
