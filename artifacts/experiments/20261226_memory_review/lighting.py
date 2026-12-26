"""Separate observation quality and life boundaries for the visual comparison."""

from paired import D, load, scene, np, dump, estimate


def analysis(k):
    xx = load("craftax", k, "places")
    yy = load("craftax", k, "places", True)
    if xx is None or yy is None:
        return
    z = np.load(D / "craftax_cells.npz")
    x, y = xx["rows"].astype(float), yy["rows"].astype(float)
    assert np.array_equal(z["rows"][:, :3], x[:, :3]) and np.array_equal(x[:, :3], y[:, :3])
    u = dict(zip(z["names"], z["rows"].T))
    kind = u["kind"]
    ids = u["world"]
    day = u["light"] >= 0.5
    lit = u["source_light"] >= 0.5
    bright = u["sun_hits"] > 0
    dark = u["sun_hits"] < u["last_run"]
    seen = u["source_light"] >= 0
    early = u["lived"] < 8
    m = {
        "life": kind == 2,
        "ordinary": kind == 1,
        "revision": kind == 3,
        "rev_same": (kind == 3) & (u["cross"] == 0),
        "rev_life": (kind == 3) & (u["cross"] == 1),
    }
    out = {}
    for cat, mask in m.items():
        result = out[cat] = {}
        for part, c in [
            ("all", mask),
            ("immediate", early),
            ("respawn", u["lived"]==0),
            ("after", u["lived"]>0),
            ("after65", (u["lived"]>0)&(u["lag"]>=65)),
            ("after256", (u["lived"]>0)&(u["lag"]>=256)),
            ("later", ~early),
            ("65+", u["lag"] >= 65),
            ("one_clear", u["last_run"] == 1),
            ("3orless", u["last_run"] <= 3),
            ("4+", u["last_run"] >= 4),
            ("varied", bright & dark),
        ]:
            for a, s in [
                ("bright_latest", lit),
                ("dark_latest", ~lit),
                ("any", seen),
                ("bright_only", ~dark),
                ("dark_only", ~bright),
            ]:
                if a != "any" and part != "all":
                    continue
                for b, y0 in [("to_bright", day), ("to_dark", ~day), ("both", seen)]:
                    on = mask & c & s & y0 & seen
                    if on.sum() < 45 or len(np.unique(ids[on])) < 8:
                        continue
                    r = scene(x[on], y[on], ids[on])
                    r["mean_light"] = np.mean(u["light"][on])
                    r["mean_prev"] = np.mean(u["source_light"][on])
                    r["lag"] = np.median(u["lag"][on])
                    r["hits"] = np.median(u["last_run"][on])
                    r["steps_into_life"] = np.median(u["lived"][on])
                    result[" ".join([part, a, b])] = r
                    if (cat == "life" and part == "all" and b != "both") or (
                        a == "any" and cat != "ordinary" and part == "immediate"
                    ):
                        fmt = lambda d: "%.3f [%.3f %.3f]" % tuple(d)
                        print(
                            k,
                            cat,
                            part,
                            a,
                            b,
                            r["cells"],
                            r["worlds"],
                            fmt(r["ratio"]),
                            fmt(r["ratio_over_denied"]),
                            fmt(r["noise"]),
                            "floor",
                            round(r["floor"][0], 2),
                            "lag",
                            r["lag"],
                            "hits",
                            r["hits"],
                        )
    dump("light_" + str(k), out)


if __name__ == "__main__":
    for ck in (1, 2):
        analysis(ck)
