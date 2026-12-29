"""Which prior rows do hard reads select? Later split of the all-head intervention.
Event labels are used only to classify already-recorded row indices.
"""

from records import D, B, save, np, load, estimate


def run():
    gpu = load("craftax", 2, "how-mamba")
    worlds = np.unique(gpu["rows"][:, 0].astype(int))
    x = [dict(np.load(D / "run" / f"bel_{i}.npz")) for i in worlds]
    m = {k: v[worlds] for k, v in np.load(B / "craftax_metadata.npz").items() if v.ndim > 1}
    z = {k: v[worlds] for k, v in np.load(B / "waking.npz").items()}
    scores = np.stack([v["data"] for v in x])[:, :, :, 0]
    labels = x[0]["names"]
    start = z["life0"]
    t = m["clock"]
    head = np.stack([v["stats"] for v in x])
    row = head[:, :, :, 3].astype(int) - 1
    assert np.all((row < z["blockbase"][:, :, None]) | (row == -1))
    keys = np.broadcast_to(np.arange(len(x))[:, None], t.shape)
    ids = np.broadcast_to(worlds[:, None], t.shape)
    back = np.full((len(x), int(t.max() + 1)), -1)
    back[keys, t] = np.arange(t.shape[1])
    k = back[keys[:, :, None], row.clip(min=0)]
    earlier = (row >= 0) & (row < start[:, :, None])
    in_life = (row >= 0) & ~earlier
    final = (row >= 0) & (k < 0)
    event = (k >= 0) & (row >= 0) & z["first"][keys[:, :, None], k]
    prior = event & earlier
    self_ = event & in_life
    assert (self_[:, :, 0] <= z["had"]).all()
    available = t >= 64
    first = z["first"] & available
    repeated = z["woke"] & z["had"] & z["available"]
    out = {}
    for name, mask in dict(
        first=first,
        first_with_reward=first & (m["reward"] > 0.5),
        first_clean=first & (z["earlier"] == 0),
        first_with_history=first & (z["earlier"] > 0),
        first_prev_hit=first & prior[:, :, 0],
        first_no_prev_hit=first & (~prior[:, :, 0]) & (z["earlier"] > 0),
        first_start0=first & (start == 0),
        first_now=first & ~earlier[:, :, 0],
        first_any_earlier=first & earlier[:, :, 0],
        repeat=repeated,
        repeat_hit=repeated & self_[:, :, 0],
        repeat_miss=repeated & ~self_[:, :, 0],
        late_ordinary=~m["sleep"] & (t >= 1265),
        late_sleep=m["sleep"] & (t >= 1265),
    ).items():
        if mask.sum() < 3:
            continue
        w = ids[mask]
        ans = out[name] = dict(n=mask.sum(), worlds=len(np.unique(w)), y=float(m["reward"][mask].mean()))
        for concept, what in dict(
            other_life=earlier, prior_paid=prior, this_paid=self_, peak=head[:, :, :, 1], last=final
        ).items():
            ans[concept] = estimate(what[mask].T, w)
        ans["nll"] = estimate([-scores[mask, 0]], w)[0]
        ans["loss"] = dict(zip(labels, estimate((scores[mask, 0, None] - scores[mask]).T, w)))
        print(
            name,
            ans["n"],
            ans["worlds"],
            "older %.2f older paid %.2f current paid %.2f"
            % (ans["other_life"][0][0], ans["prior_paid"][0][0], ans["this_paid"][0][0]),
            "exact cost",
            np.round(ans["loss"]["exact1"], 4),
        )
    save("waking", out)


if __name__ == "__main__":
    run()
