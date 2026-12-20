"""Exploratory decomposition of the single-look decision. Identical world and history. No external cue."""

from analysis import gather, judge, np


def main():
    for suffix, name in [("", "matched"), ("_second", "confirmation")]:
        z = gather(f"samples_{name}_ramp_01")
        idx, t, stratum = z["site_twin"].T
        slots = {v: i for i, v in enumerate(z["rows"])}
        g = np.array([slots[q] for q in idx])
        legal = z["site_expert"]
        score = z["site_c2_logit"].astype(float)
        sharp = lambda p: np.eye(49)[p.argmax(1)]
        policies = dict(
            current=z["site_mass"],
            motor_mode=sharp(score),
            predictive_mode=sharp(z["site_off_mass"]),
            current_mode=sharp(z["site_mass"]),
            held=z["site_held_mass"],
            uniform=np.ones_like(score) / 49,
        )
        obs = dict(
            visual=z["site_return_visual"], outcome=z["site_return_joint"], action=z["site_utility_revise"]
        )
        table = {}
        for a, p in policies.items():
            s = {}
            for d, y in obs.items():
                x = (p * (y.astype(float) - y.astype(float).mean(1, keepdims=True))).sum(1)
                for k, bit in [("ordinary", 1), ("change", 2), ("death", 4)]:
                    ok = (stratum & bit) != 0
                    if d == "action":
                        ok = ok & legal
                    bins = lambda v: np.bincount(g[ok], weights=v[ok], minlength=len(slots))
                    s[k + "_" + d] = np.c_[bins(x), bins(np.ones_like(x))]
            table[a] = s
        judge(
            table,
            [
                ("motor_mode", "current"),
                ("current_mode", "current"),
                ("motor_mode", "predictive_mode"),
                ("current", "held"),
            ],
            "preference" + suffix,
            z["rows"],
        )


if __name__ == "__main__":
    main()
