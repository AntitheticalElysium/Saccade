"""Log odds of nominal damage under paired worlds, first without conditioning on outcomes then on attack.
All four conditions at fixed receiver. Positive means preference shifted toward memory's nominal severity.
"""

from forecast_metrics import D, meta, groups, dump, signed, c, late, tired, np
from pathlib import Path


def main(k=2):
    masks, sets = groups()
    ties = sets["zombie_damage"]
    contact = np.load(D / "contacts.npz")["attacks"]
    a = meta()["zombie_damage"].astype(int)[:, None]
    b = a[masks["zombie_damage_other"]]
    sel = (contact == 1) & (~tired) & (c["new_ach"] == 0) & (c["health"] > np.maximum(a, b))
    act = (contact > 0) & ~tired
    views = {
        "late_clean": late & sel,
        "late_rise": late & sel & (b > a),
        "late_fall": late & sel & (b < a),
        "all_clean": sel,
        "early_clean": sel & ~late,
        "late_attack": late & act,
        "late_other": late & ~act & ~tired & (c["dhealth"] < 0),
        "late_ordinary": late & ~act & ~tired,
        "late_asleep": late & tired & (contact > 0),
        "first64": c["clock"] < 64,
        "late": late,
    }
    for i in range(1, 6):
        views["true_" + str(i)] = late & sel & (a == i)
    reports = {}
    data = {}
    for name in ("old", "new"):
        path = D / f"amount_{name}_{k}.npz"
        if not path.is_file():
            continue
        n = np.load(path)
        assert np.array_equal(n["groups"], ties)
        x = n["values"].astype(float)
        assert np.isfinite(x[ties]).all()
        lp = np.load(D / f"forecast_{name}_{k}.npz")
        cols = [
            lp["names"].tolist().index(z) for z in ("zombie_damage_same", "zombie_damage_other", "own", "none")
        ]
        actual = lp["values"][..., 0][:, cols].astype(float)
        assert actual.shape == x.shape[:-1] and np.isfinite(actual[ties]).all()
        valid = ties.ravel()
        if name == "new":
            before = c["clock"][valid] < 64  # a reset contributes an observation but no transition
            assert np.array_equal(x[valid, 0][before], x[valid, 1][before])
        pa = np.take_along_axis(x, a[:, None, :, None], axis=3)[:, :, :, 0]
        pb = np.take_along_axis(x, b[:, None, :, None], axis=3)[:, :, :, 0]
        mass = np.exp(x[..., 1:])
        neg = mass.sum(-1)
        cond = (mass @ np.arange(1.0, 6.0)) / neg
        z = data[name] = {}
        for label, i, j in (("donor", 0, 1), ("own", 2, 3)):
            z[label] = dict(
                log_odds=(pa - pb)[:, i] - (pa - pb)[:, j],
                severity=np.sign(a - b) * (cond[:, i] - cond[:, j]),
                severity_ratio=(cond[:, i] - cond[:, j]) / np.where(a == b, np.nan, a - b),
                actual=actual[:, i] - actual[:, j],
                predicted=(pa[:, i] - pa[:, j]),
                conditional=(pa[:, i] - pa[:, j]) - np.log(neg[:, i] / neg[:, j]),
                likelihood=np.log(neg[:, i] / neg[:, j]),
                five_bin=neg[:, i] - neg[:, j],
                baseline_mass=neg[:, i],
                p_nominal=np.exp(pa[:, i]) / neg[:, i],
                p_none=x[:, i, :, 0] - x[:, j, :, 0],
            )
    if len(data) == 2:
        data["extra"] = {q: {n: a0 - data["old"][q][n] for n, a0 in col.items()} for q, col in data["new"].items()}
    for name, comps in data.items():
        out = reports[name] = {}
        for key, mask in views.items():
            d = out[key] = {
                h: {field: signed(gap, key, mask, ties) for field, gap in vals.items()}
                for h, vals in comps.items()
            }
            if key in ("late_clean", "late_ordinary", "late_rise", "late_fall", "first64", "late_attack"):
                print(
                    name,
                    key,
                    d["donor"]["actual"].get("n"),
                    *[
                        str(h)
                        + ":"
                        + ",".join(
                            n + "=" + " ".join(f"{x:.4g}" for x in d[h][n].get("delta", []))
                            for n in ("log_odds", "severity", "actual")
                        )
                        for h in d
                    ],
                )
    dump(f"amount_effect_{k}", reports)


if __name__ == "__main__":
    main()
