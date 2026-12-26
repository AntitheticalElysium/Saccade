"""Unpack the independent law comparison by source. Inspect only tagged, eligible DEV transitions."""

from forecast_metrics import D, meta, groups, dump, signed, c, late, wake, np, tired, target, show
from design import SOURCE


def marks():
    world = meta()
    hits = []
    for g in range(89, 95):
        with np.load(SOURCE / f"batch-{g:06d}.npz") as f:
            n = f["ep_T"]
            idx = np.arange(len(n))
            pos = f["s_pos"]
            mob = f["s_zombies_p"]
            cd = f["s_zombies_cd"]
            ok = f["s_zombies_m"]
            w = np.repeat(idx, n)
            s = np.arange(len(w)) + w
            attack = (cd[s + 1] == 5) & ok[s] & (cd[s] <= 0) & (np.abs(mob[s] - pos[s + 1, None]).sum(-1) == 1)
            hits.extend(attack.sum(1).reshape(24, 2520))
    n = np.array(hits)
    awake = (n > 0) & ~tired
    single = (n == 1) & ~tired
    clean = single & (c["health"] > world["zombie_damage"][:, None]) & (c["new_ach"] == 0)
    checks = {}
    for k in (1, 2, 3, 4, 5):
        subset = clean & (world["zombie_damage"][:, None] == k)
        checks[k] = dict(n=int(subset.sum()), fraction=float((-c["dhealth"][subset] == k).mean()))
    groupsH = {
        "attack": awake,
        "late_attack": awake & late,
        "late_minus": (c["dhealth"] < 0) & ~tired & (n == 0) & late,
        "late_clean": clean & late,
        "early_clean": clean & ~late,
        "late_asleep": (n > 0) & tired & late,
        "sleep_attack": (n > 0) & tired,
        "late_harm": late & (c["dhealth"] < 0) & ~tired,
        "first_in_world": awake & (awake.cumsum(1) == 1),
        "later_attack": awake & (awake.cumsum(1) > 1),
        "late_recovery": late & (c["dhealth"] > 0),
        "late_mixed": late & (n > 1) & ~tired,
        "no_exposure": c["clock"] < 64,
    }
    matched = groups()[0]["zombie_damage_same"]
    other = groups()[0]["zombie_damage_other"]
    past = []
    for i in range(len(awake)):
        visible = []
        for donor in (matched[i], other[i]):
            ix = c["clock"][donor][awake[donor]]
            visible.append(np.searchsorted(ix, wake["blockbase"][i]) > 0)
        past.append(visible[0] & visible[1])
    groupsH["both_with_evidence"] = np.stack(past) & late & awake
    np.savez_compressed(D / "contacts.npz", attacks=n)
    return checks, groupsH


def run():
    test, h = marks()
    print("Magnitude", test)
    out = {"control": test}
    ties = groups()[1]["zombie_damage"]
    for k in (2, 1):
        changes = {}
        for name in ["old", "new"]:
            p = D / f"forecast_{name}_{k}.npz"
            if not p.exists():
                continue
            f = np.load(p)
            labels = f["names"].tolist()
            z = f["values"].astype(float)
            delta = (
                z[:, labels.index("zombie_damage_same"), :, 0] - z[:, labels.index("zombie_damage_other"), :, 0]
            )
            changes[name] = delta
        if len(changes) == 2:
            changes["difference"] = changes["new"] - changes["old"]
        for name, gap in changes.items():
            report = out[f"{name}{k}"] = {key: signed(gap, key, on, ties) for key, on in h.items()}
            for key in ["late_attack", "late_minus", "late_asleep", "late_clean", "both_with_evidence"]:
                d = report[key]
                if d:
                    print(k, name, key, d["n"], d["groups"], show(d["delta"]), round(d["p_flip"], 4))
    dump("contact_effect", out)


if __name__ == "__main__":
    run()
