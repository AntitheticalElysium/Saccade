"""Paired independent games, average the two common random assignments before bootstrap."""

from .base import parts, measure, np, write


def main():
    z = parts("pilot")
    z.update(parts("slow"))
    ep = z["ep"]
    death = z["death"].astype(bool)
    terminal = z["end"].astype(bool)
    assert len(set(ep)) == len(ep) == 192
    assert (death[:, -1] == terminal).all()
    r = {}
    for arm in ["fixed", "new", "scale", "rescale", "slow", "published", "candidate"]:
        for ref in ["uniform", "published", "fixed"]:
            if arm == ref:
                continue
            compare = {}
            for name, key, mask in [
                ("visual", "visual", ~terminal),
                ("reward", "reward", ~death & (z["reward"] == 0)),
                ("changed_reward", "reward", ~death & (z["reward"] != 0)),
                ("continued", "cont", ~death),
                ("termination", "cont", death),
                ("joint", "joint", np.ones_like(death, bool)),
            ]:

                def gap(k):
                    return z[arm + "_" + k] - z[ref + "_" + k]

                delta = (gap("reward") + gap("cont") if key == "joint" else gap(key)).mean(1)
                compare[name] = measure(ep, delta, mask)
            if ref == "uniform":
                print(arm, [(k, round(v["mean"], 5)) for k, v in compare.items()])
            r[arm + "_vs_" + ref] = compare
    write("dev", r)


if __name__ == "__main__":
    main()
