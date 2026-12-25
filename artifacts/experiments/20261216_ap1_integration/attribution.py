"""Hold the world and current counterfactual labels fixed, cross the two scoring channels and stress individual large effects."""

from .common import np, OUT, measure, dump, Data, G
from .path_stats import load_parts


def soft(x):
    p = np.exp((x - x.max(-1, keepdims=True)) / 0.125)
    return p / p.sum(-1, keepdims=True)


def main():
    d = Data()
    u = load_parts("visual", 40)
    a = np.load(OUT / "decision.npz")
    ep = a["ep"]
    ages = d.starts[ep] + a["time"]
    grid = np.concatenate([z["grid"].reshape(-1, 63) for z in G.episode_grids(d.l)])[ages]
    grid[:, 31] = 0
    i, j = np.where(grid == 1)
    windows = np.indices((7, 7)).reshape(2, -1).T + 1
    covers = np.abs(windows[None] - np.stack([j // 9, j % 9], -1)[:, None]).max(-1) <= 1
    s = a["scores"].astype(float)
    len(ep)
    result = {}
    arms = {}
    for o in (6, 10, 0):
        for v in (6, 10, 0):
            p = soft((s[:, o - 1, :, 0] if o else 0 * s[:, 0, :, 0]) + (s[:, v - 1, :, 1] if v else 0))
            if o == v and o:
                np.testing.assert_allclose(p, a["prob"][:, o - 1], atol=0.00001)
            arms[f"{o}_{v}"] = p
    for tag, p in arms.items():
        record = dict(
            zombie=measure(ep[i], (p[i] * covers).sum(-1)),
            hud=measure(ep, p[:, 35:].sum(-1)),
            tv_vs_published=measure(ep, 0.5 * np.abs(p - arms["6_6"]).sum(1)),
        )

        def report(k, idx, truth):
            delta = (p[idx] * truth).sum(1) - truth.mean(1)
            incumbent = (arms["6_6"][idx] * truth).sum(1) - truth.mean(1)
            record[k] = dict(
                change=measure(ep[idx], delta),
                relative_to_published=measure(ep[idx], delta, y=incumbent),
                leave_one_range=np.quantile((delta.sum() - delta) / (len(delta) - 1), [0, 1]),
            )

        report("changed", (a["r"] != 0) & ~a["d"], a["actual"][(a["r"] != 0) & ~a["d"]].sum(2))
        report("terminal", a["d"], a["actual"][a["d"]].sum(2))
        report("interior_joint", slice(256, 384), a["actual"][256:384].sum(2))
        report("interior_visual", u["idx"][:128], u["with_store"][:128, :, 1].astype(float))
        result[tag] = record
        print(
            tag,
            np.round(
                [record[k]["mean"] for k in ("zombie", "hud", "tv_vs_published")]
                + [record[k]["change"]["mean"] for k in ("changed", "terminal", "interior_visual")],
                5,
            ),
        )
    dump("attribution", result)


if __name__ == "__main__":
    main()
