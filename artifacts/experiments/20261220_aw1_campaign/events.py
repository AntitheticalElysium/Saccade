"""Exploratory. Is the motor target predictable in the enriched cases only? No selection by these results."""

from analysis import judge, gather, np, ROOT, save


def report(suffix=""):
    table = {}
    for k in ("ramp_01", "ramp_11") if suffix else ("ramp_01", "ramp_11", "live_10", "live_00"):
        z = gather(("samples_confirmation_" if suffix else "samples_matched_") + k)
        index, t, draw = z["site_twin"].T
        group = {v: i for i, v in enumerate(z["rows"])}
        ix = np.array([group[v] for v in index])
        act = z["label"][ix, t, 0]
        done = z["dead"][ix, t]
        change = (z["reward"][ix, t] != 0) & (~done)
        actual = z["site_utility_revise"].astype(float)
        target = actual - actual.mean(1, keepdims=True)
        forecast = z["site_c2_logit"].astype(float)
        forecast -= forecast.mean(1, keepdims=True)
        s = (target * forecast).sum(1) / np.maximum(
            1.0e-14, np.linalg.norm(target, axis=1) * np.linalg.norm(forecast, axis=1)
        )
        p = z["site_mass"]
        total = (p * target).sum(1)
        motor = ((p - z["site_held_mass"]) * target).sum(1)
        b3 = ((p - z["site_swap_mass"]) * target).sum(1)
        groups = {
            "ordinary": draw & 1 != 0,
            "change": draw & 2 != 0,
            "death": draw & 4 != 0,
            "quiet": (~change) & (~done),
            "move": (act >= 1) & (act <= 4),
            "interact": act == 5,
            "craft": act >= 11,
        }
        outputs = {}
        for role, mask in groups.items():
            yes = mask & z["site_expert"]
            bins = lambda x: np.bincount(ix[yes], weights=x[yes], minlength=len(group))
            for label, d in dict(
                corr=s,
                acquired=total,
                motor=motor,
                intention=b3,
                best=target.max(1),
                selected=target[np.arange(len(act)), forecast.argmax(1)],
                sigma=target.std(1),
            ).items():
                outputs[role + "_" + label] = np.c_[bins(d), bins(np.ones_like(d))]
        table[k] = outputs
    judge(table, [("ramp_11", "ramp_01")], "events" + suffix, z["rows"])


if __name__ == "__main__":
    report()
