"""A case study and the corresponding aggregate causal test on a conservative subset."""

from .core import np, restore, RUN, measure, write, cat, log, S, Q
from .dataset import arr


def subset():
    v = restore("locate")
    files = cat([dict(np.load(p)) for p in sorted(RUN.glob("engine_dev7_????.npz"))])
    np.testing.assert_array_equal(files["id"][v["idx"]], v["idx"])
    end_step = files["delta"][v["idx"], :, :, -2]
    moved = end_step.any(-1).all(-1)
    visible = np.abs(v["loc"][v["actual"]]) <= np.max(np.abs(restore("camera")["offset"]), axis=0)
    outside = ~visible.all(-1)
    m = v["stable"] & (v["actual"] != v["nominal"]) & v["valid_actual"][0] & v["valid_nominal"][0] & moved
    table = restore("dev7_plans")
    rows = table["index"][v["idx"]]
    np.testing.assert_array_equal(v["plans"], table["plans"][v["idx"]])
    time = table["rows"][v["idx"], 1]
    np.testing.assert_array_equal(arr("dev", "options", "t")[rows], time)
    previous = arr("dev", "options", "old_time")[rows[:, None], v["actual"]]
    e = v["e"]
    y = v["payoff"]

    def err(key):
        return abs(v[key] - y).mean(0)

    summary = {}
    for name, mask in [
        ("moved", m),
        ("outside", m & outside),
        ("remote", m & outside & (time[:, None] - previous > 8)),
    ]:

        def mass(alt, at):
            x = v["alternate"] if alt else v["attention"][:, :, :, -1]
            return np.take_along_axis(x, v[at][None, ..., None], axis=3)[..., 0].mean(0)

        summary[name] = dict(
            before=measure(e, mass(False, "actual"), mask, mass(False, "nominal")),
            after=measure(e, mass(True, "actual"), mask, mass(True, "nominal")),
            shift=measure(e, err("redirected"), mask, err("raw")),
            deletion=measure(e, err("without_actual"), mask, err("without_nominal")),
            reaction=measure(
                e,
                abs(v["without_actual"] - v["raw"]).mean(0),
                mask,
                abs(v["without_nominal"] - v["raw"]).mean(0),
            ),
        )
    write("strict", summary)
    log(summary["outside"])
    u = v["raw"].mean(0)
    contrast = np.minimum(u - v["redirected"].mean(0), u - v["without_actual"].mean(0))
    selected = m & outside & (y > 0.9) & (u > 0.6) & (contrast > 0.2)
    i, j = np.argwhere(selected)[0]
    assert i == 120 and j == 1
    a, b = v["actual"][i, j], v["nominal"][i, j]
    slot = v["loc"][[a, b]]
    tiles = []
    labels = dict(np.load(S.LABELS / "s0_dev_labels.npz"))
    ep = next(x for ix, x in enumerate(Q.G.episode_grids(labels)) if ix == e[i])
    for k, s in zip((a, b), slot):
        t = time[i]
        when = arr("dev", "options", "old_time")[rows[i], k]
        place = ep["pos"][t] + s
        idx = np.flatnonzero((Q.OFF == place - ep["pos"][when]).all(1)).item()
        tiles.append(
            dict(
                frame=int(when),
                slot=int(idx),
                xy=s,
                kind=int(ep["view"][when].reshape(-1)[idx]),
                occupancy=int(ep["grid"][when].reshape(-1)[idx]),
            )
        )
    shifted = v["shift"][:, i, j].mean(0).cumsum(0)
    out = dict(
        episode=int(e[i]),
        time=int(time[i]),
        choice=int(j),
        tapes=files["reward"][v["idx"][i], j, :, -1],
        eligible=int((m & outside).sum()),
        illustrations=int(selected.sum()),
        sites=tiles,
        labels=v["plans"][i, j],
        deltas=v["delta"][i, j],
        positions=shifted,
        reward={k: v[k][:, i, j] for k in ["raw", "without_actual", "without_nominal", "redirected"]},
    )
    data = {}
    for name, wt in [("forecast", v["attention"][:, i, j, -1]), ("displaced", v["alternate"][:, i, j])]:
        data[name] = dict(attention=wt.mean(0), peak=v["loc"][wt.argmax(1)])
    out.update(data)
    out["coordinates"] = v["loc"]
    write("example", out)
    log(out["episode"], out["sites"], out["illustrations"], out["tapes"])


if __name__ == "__main__":
    subset()
