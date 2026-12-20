"""Fixed interface follow-up. Same eye and simulator criteria."""

from judge import policies, choices, paired, E, np, write


def run():
    p = policies(False)
    p.update(pool=choices("pool"), pool_last=choices("pool_last"), pool_off=choices("pool", "off"))
    metrics = {}
    for k in [
        "visual",
        "visual_a",
        "visual_b",
        "joint",
        "visual_return",
        "changed",
        "death",
        "continued",
        "reward",
        "zombie",
        "skeleton",
        "expert",
        "judge",
        "pay",
        "pay_all",
    ]:
        v, use = E.metrics[k]
        metrics[k] = {n: np.einsum("snw,nw->sn", q, v) for n, q in p.items()}, use
    pairs = [("pool", k) for k in ["plain", "pool_last", "pool_off", "layer", "uniform", "published"]]
    q = paired("pool_scores", metrics, pairs)
    save = {}
    for a, b in pairs:
        score = q[a + "_vs_" + b]
        tv = 0.5 * np.abs(p[a][:, E.ordinary] - p[b][:, E.ordinary]).sum(2).mean(1)
        save[b] = tv.tolist()
        print(
            b,
            *(round(score[k]["delta"][0], 6) for k in ["visual", "joint", "changed", "death", "zombie"]),
            float(tv.mean()),
        )
    write("pool_shift", save)


if __name__ == "__main__":
    run()
