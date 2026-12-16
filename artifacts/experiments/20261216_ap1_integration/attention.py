"""What evidence was actually covered? Hold per-episode eye distribution or the scene fixed."""

from .common import C, Data, G, OUT, Q, dump, measure, np
from .trace import summary


def coverage(fx):
    return (
        np.max(np.abs(fx[:, None, :] - np.indices((9, 9)).reshape(2, -1)[None].transpose(0, 2, 1)), axis=-1)
        <= 1
    )


def main():
    d = Data()
    L = d.l
    labels = np.concatenate([r["grid"].reshape(-1, 63) for r in G.episode_grids(L)])
    labels[:, 31] = 0
    x = d.tape
    assert x.min() >= 1 and x.max() <= 7
    ep = np.repeat(np.arange(len(d.ep)), d.lengths + 1)
    joined = np.arange(len(ep)) != d.starts[ep]
    order = (x[:, 0] - 1) * 7 + x[:, 1] - 1
    baseline = coverage(C.CENTRES.numpy()).astype(float)
    hist = np.array(
        [
            np.bincount(order[a + 1 : a + length + 1], minlength=49) / length
            for a, length in zip(d.starts, d.lengths)
        ]
    )
    offset = np.arange(len(x)) - d.starts[ep]
    freq = hist @ baseline
    near = np.max(abs(Q.OFF), axis=1) <= 2

    def distance(k):
        idx = offset >= k
        dist = np.abs(x[idx] - x[np.flatnonzero(idx) - k])
        return dict(
            stay=np.mean(dist.max(1) == 0),
            mean_length=np.mean(np.linalg.norm(dist, axis=1)),
            overlap=np.mean((3 - dist).clip(min=0).prod(1) / 9),
        )

    prev = distance(1)

    def summary_mobs(key, ix):
        n, cells = np.nonzero((labels > 0) & (labels == key if key else True) & ix[:, None])
        hit = baseline[order[n], cells]
        return dict(
            raw=measure(ep[n], hit, y=baseline.mean(0)[cells]),
            within_game=measure(ep[n], hit, y=freq[ep[n], cells]),
            near=measure(ep[n], hit, near[cells], freq[ep[n], cells]),
            far=measure(ep[n], hit, ~near[cells], freq[ep[n], cells]),
        )

    counts = dict(
        fix=summary(np.bincount(order[joined], minlength=49) / joined.sum()),
        distance=prev,
        longer=distance(10),
        entities={},
    )
    # Compare each animal to the exact gaze frequencies from that game applied to its screen positions.
    for i, tag in enumerate(["any", *G.KINDS]):
        counts["entities"][tag] = {}
        for name, sel in [
            ("all", joined),
            ("night", joined & (L["s_light"] < 0.5)),
            ("day", joined & (L["s_light"] >= 0.5)),
        ]:
            counts["entities"][tag][name] = summary_mobs(i, sel)
    event = np.zeros(len(x), int)
    event[np.arange(len(x))[np.r_[np.diff(ep) == 0, False]]] = np.select(
        [L["t_terminated"], L["t_reward"] < 0, L["t_reward"] > 0], [3, 2, 1], 0
    )
    counts["events"] = {}
    for j, name in enumerate(("none", "positive", "negative", "terminal")):
        keep = (event == j) & joined
        counts["events"][name] = {}
        for slot, lab in [(63, "health"), (68, "wood"), (75, "iron_axe"), (31, "self")]:
            counts["events"][name][lab] = measure(ep, baseline[order, slot], keep, freq[ep, slot])
    counts["same_expected"] = np.average(np.sum(hist**2, axis=1), weights=d.lengths)
    print("actual", prev, counts["same_expected"], flush=True)
    for k, r in counts["entities"].items():
        print(k, r["all"]["within_game"], flush=True)
    dump("attention", counts)

    a = dict(np.load(OUT / "head_panel.npz"))
    probs = a["p"]
    pub = a["served"]
    ids = a["ep"]
    ix = d.starts[ids] + a["t"]
    labs = labels[ix]

    def stats(p):
        q = p.mean(0)
        cc = summary(q)
        mob = labs > 0
        num = mob.sum(1)
        act = p @ baseline[:, :63]
        marginal = q @ baseline[:, :63]
        count = measure(
            ids, (act * mob).sum(1) / num.clip(min=1), num, (marginal * mob).sum(1) / num.clip(min=1)
        )
        return dict(
            marginal=cc,
            effective=float(np.exp(-np.sum(p * np.log(p.clip(1e-30)), 1)).mean()),
            top_mass=float(p.max(1).mean()),
            conditional_distance=float(0.5 * np.abs(p - q).sum(1).mean()),
            entity_coverage=count,
        )

    result = {}
    for k in range(10):
        z = probs[k, :, k]
        P = probs[9, :, k]
        Q0 = probs[k, :, 5]
        old = pub[k]

        def diff(a, b):
            return float(np.abs(a - b).sum(1).mean() * 0.5)

        info = dict(
            candidate=stats(z),
            published=stats(old),
            on_final_world=stats(P),
            six_on_world=stats(Q0),
            candidate_vs_6=diff(z, Q0),
            versus_served=diff(z, old),
            current_head_frozen_change=diff(z, P),
            world_features_scale=float(a["xnorm"][k].mean()),
        )
        if k:
            info.update(
                fixed_world_head=diff(probs[k, :, k - 1], z),
                fixed_head_world=diff(probs[k - 1, :, k - 1], probs[k, :, k - 1]),
            )
        result[k + 1] = info
        print(k + 1, round(info["candidate"]["effective"], 2), round(info["versus_served"], 3), flush=True)
    dump("panel", result)


if __name__ == "__main__":
    main()
