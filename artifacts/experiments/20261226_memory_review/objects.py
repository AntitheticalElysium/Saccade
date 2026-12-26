"""What was truly missing on a maze object return? Native scores, DEV label cross-check only."""

from paired import D, G, dump, load, np, scene


def tags():
    z = np.load(G.parent / "20261223_maze_judge/panel/dev.npz")
    lab = z["cell_label"]
    use = lab == 4
    kind = z["cell_kind"]
    obj = z["cell_on_object"]
    cid = z["cell_cell"]
    prev = z["cell_last"]
    assert np.all(prev[use] >= 65)
    assert np.array_equal(cid, np.arange(len(cid)) % 81)
    times = z["cell_t"]
    world = z["cell_maze"]
    touch = np.full(len(use), -1)
    match = np.zeros(len(use), bool)
    npoints = np.zeros(len(use), int)
    nmask = np.zeros(len(use), int)
    requested = np.zeros(len(use), bool)
    for i, (g, j) in enumerate(z["mazes"]):
        on = np.where((obj > 0) & (world == i))[0]
        if len(on) == 0:
            continue
        with np.load(G.parent / f"20261223_maze_judge/raw/raw-{g:05d}.npz") as f:
            seg, shown, goal = (f[f"{j}_{a}"] for a in ("shown", "shown_pixels", "goal"))
        t = times[on].astype(int)
        bins = seg[t].reshape(len(t), 9, 7, 9, 7).transpose(0, 1, 3, 2, 4).reshape(len(t), 81, 7, 7)
        pixels = bins[np.arange(len(on)), cid[on]]
        count9 = (pixels[:, 1::2, 1::2] > 0).sum((1, 2))
        count49 = (pixels > 0).sum((1, 2))
        best = np.argmax(np.stack([(pixels == a + 1).sum((1, 2)) for a in range(shown.shape[1])], 1), 1)
        at = np.arange(len(shown))[:, None]
        earlier = np.maximum.accumulate(np.where(shown > 0, at, -1), 0)
        gap = t - earlier[t - 1, best]
        touch[on] = np.where((count49 > 0) & (earlier[t - 1, best] >= 0), gap, -1)
        npoints[on] = count9
        nmask[on] = count49
        match[on] = count9 == obj[on]
        requested[on] = best == goal[t]
    masks = {
        "all": use,
        "other_angle": use & (z["cell_angle"] >= 30),
        "similar": use & (z["cell_angle"] < 30),
        "majority_object": use & (obj >= 5),
        "all_nine_object": use & (obj == 9),
        "center_object": use & (kind == 3),
        "any_object": use & (obj > 0),
        "no_object": use & (obj == 0),
        "floor": use & (kind == 1) & (obj == 0),
        "wall": use & (kind == 2) & (obj == 0),
        "majority_object_missing": use & (obj >= 5) & (touch >= 65),
        "majority_object_recent": use & (obj >= 5) & (touch > 0) & (touch < 65),
        "majority_object_requested": use & (obj >= 5) & requested,
        "majority_object_other": use & (obj >= 5) & ~requested,
        "accurate_depth": use & (z["cell_gap"] <= 0.05),
        "depth_off": use & (z["cell_gap"] > 0.05),
        "200_plus": use & (prev >= 200),
    }
    core = masks["majority_object"]
    summary = {
        "coverage": {n: [int(s.sum()), len(np.unique(world[s]))] for n, s in masks.items()},
        "minimum_last": int(prev[use].min()),
        "maximum_last": int(prev[use].max()),
        "median_last": float(np.median(prev[use])),
        "exact_nine": int(match[core].sum()),
        "majority_still": int((npoints[core] >= 5).sum()),
        "pixels_any": int((nmask[core] > 0).sum()),
        "missing_previous": int((touch[core] < 0).sum()),
    }
    valid = np.isin(lab, [1, 2, 4])
    np.savez_compressed(D / "surface_groups.npz", **{k: v[valid] for k, v in masks.items()})
    dump("surface_coverage", summary)
    print(summary)


def result(k):
    s = load("maze", k, "places")
    if s is None:
        return
    y = load("maze", k, "places", True)
    prior = s["rows"].astype(float)
    np.testing.assert_array_equal(prior[:, :3], np.load(D / "maze_cells.npz")["rows"][:, :3])
    m = np.load(D / "surface_groups.npz")
    assert np.array_equal(m["all"], np.isin(prior[:, 2], [1, 4]))
    if y is not None:
        y = y["rows"].astype(float)
        np.testing.assert_array_equal(prior[:, :3], y[:, :3])
    out = {}
    for name in m.files:
        v = m[name]
        if v.sum() < 8 or len(np.unique(prior[v, 0])) < 3:
            continue
        if y is None:
            continue
        comp = out[name] = scene(prior[v], y[v], prior[v, 0])
        print(
            k,
            name,
            comp["cells"],
            comp["worlds"],
            *[
                n + ":" + str(np.round(comp[n], 3).tolist())
                for n in ("ratio", "denied", "noise", "ratio_over_denied")
            ],
        )
    if out:
        dump(f"object_{k}", out)


if __name__ == "__main__":
    if not (D / "surface_groups.npz").exists():
        tags()
    for k in [2, 1]:
        result(k)
