"""Evaluate acquisition and specific behaviors on real held-out action histories. All labels are post hoc only."""

from analysis import ROOT, gather, np, judge, save
from saccade import data as D, train as T


def main():
    eps = D.load_split(T.load_cfg())["dev"]
    data = np.load(ROOT.parents[1] / "eda/s0/s0_dev_labels.npz")
    order = {(i, j): k for k, (i, j) in enumerate(zip(data["ep_shard"], data["ep_slot"]))}
    src = np.array([order[e.shard, e.slot] for e in eps])
    off = np.r_[0, (data["ep_T"] + 1).cumsum()[:-1]]
    reference = gather("samples_motors")
    ep = reference["rows"]
    n = len(ep)
    valid = reference["legal"]
    i = off[src[ep], None] + np.arange(256)[None] * valid
    expect = reference["label"][:, :, 0]
    check = data["t_action"][np.where(valid, i - src[ep, None], 0)]
    assert np.array_equal(check[valid], expect[valid])
    view = data["s_view"][i]
    player = data["s_pos"][i]
    mob = {}
    for k in ["zombies", "skeletons", "cows", "arrows"]:
        cell = data["s_" + k + "_p"][i].astype(int) - player[:, :, None, :] + [3, 4]
        good = data["s_" + k + "_m"][i].astype(bool) & (cell >= 0).all(-1) & (cell < [7, 9]).all(-1)
        mob[k] = (cell, good)
    low = data["s_light"][i] < 0.5
    times = np.arange(256)[None]
    natural = valid & (times >= 8)
    use = reference["mask"][:, :, 0] & natural
    tables = np.argwhere(view == 11)
    table_area = (view == 11).any((-1, -2))
    results = {}
    hist = {}
    for name in [
        "motors",
        "live_direct",
        "live_endpoint",
        "live_late",
        "live_00",
        "live_10",
        "ramp_01",
        "ramp_11",
    ]:
        a = gather("samples_" + name)
        for k in ("rows", "reward", "mask", "label", "legal", "dead", "site_twin"):
            assert np.array_equal(reference[k], a[k])
        f = a["conf"][:, :, 3].astype(int)
        y, x = f // 7 + 1, f % 7 + 1
        coords = np.stack([y, x], 2)
        s = {}

        def add(k, measure, sel=natural):
            s[k] = np.c_[(measure * sel).sum(1, dtype=float), sel.sum(1, dtype=float)]

        add("hud", y >= 6)
        add("hud_both", y == 7)
        add("center", (abs(y - 3) <= 1) & (abs(x - 4) <= 1))
        add("repeat", f == np.roll(f, 1, 1))
        add("versus_published", f != reference["conf"][:, :, 3])
        h = (np.bincount(f[natural], minlength=49) / natural.sum()).reshape(7, 7)
        hist[name] = h.tolist()
        for k, (cell, good) in mob.items():
            hit = (good & (abs(cell - coords[:, :, None]) <= 1).all(-1)).any(-1)
            visible = natural & good.any(-1)
            add(k, hit, visible)
            add(k + "_dark", hit, visible & low)
            distance = np.abs(cell - [3, 4]).sum(-1)
            add(k + "_close", hit, natural & (good & (distance <= 2)).any(-1))
        covered = np.zeros_like(valid)
        b, t, y0, x0 = tables.T
        take = (abs(y0 - y[b, t]) <= 1) & (abs(x0 - x[b, t]) <= 1)
        covered[b[take], t[take]] = True
        add("table", covered, natural & table_area)
        add("hud_craft", y >= 6, use & (expect >= 11))
        add("hud_move", y >= 6, use & (expect >= 1) & (expect <= 4))
        if "score" in a:
            score = a["score"][:, :, a["names"].tolist().index("revise")].astype(float)
            act = score.argmax(2)
            for key, sel in [
                ("move", (expect >= 1) & (expect <= 4)),
                ("interact", expect == 5),
                ("craft", expect >= 11),
                ("wood", expect == 11),
                ("stone", expect == 12),
                ("place_table", expect == 8),
                ("sleep", expect == 6),
            ]:
                add(key + "_acc", act == expect, use & sel)
                add(key + "_logp", -a["nll"][:, :, a["names"].tolist().index("revise"), 0], use & sel)
            add("p_craft_far", score[:, :, 11:].sum(2), use & ~table_area)
        results[name] = s
    pairs = [
        ("ramp_11", "live_00"),
        ("ramp_11", "live_10"),
        ("ramp_11", "ramp_01"),
        ("live_direct", "live_endpoint"),
        ("live_direct", "live_late"),
        ("live_endpoint", "motors"),
    ]
    judge(results, pairs, "gaze_detail", ep)
    save("spatial", hist)


if __name__ == "__main__":
    main()
