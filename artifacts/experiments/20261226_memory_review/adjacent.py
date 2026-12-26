"""Compare two ways to factor out overall visual changes. Keep the same support as each relevant group."""

from paired import load, D, dump, cuts, np, ci, bootstrap


def run(where):
    result = {}
    for k in [1, 2]:
        u = load(where, k, "places")
        v = load(where, k, "places", True)
        if u is None or v is None:
            continue
        x, y = u["rows"].astype(float), v["rows"].astype(float)
        np.testing.assert_array_equal(x[:, :3], y[:, :3])
        group = x[:, 0].astype(int)
        raw = np.load(D / (where + "_cells.npz"))
        sets = cuts(where, dict(zip(raw["names"].tolist(), raw["rows"].T)))
        current = sets["current"]
        r = result[str(k)] = {}
        for key in (
            "away",
            "away_65",
            "life",
            "revision",
            "revision_same",
            "revision_life",
            "angle",
            "all_return",
        ):
            on = sets.get(key)
            if on is None:
                continue
            ids = np.unique(group[on])

            def totals(z, sel, col):
                return np.bincount(group[sel], z[sel, col], minlength=group.max() + 1)[ids]

            W = bootstrap(len(ids))
            values = {}
            for tag, sel, col in (
                ("new_vs_old", on, 3),
                ("visible", current, 3),
                ("no_access", on, 4),
                ("visible_no_access", current, 4),
            ):
                values[tag] = (W @ totals(x, sel, col)) / (W @ totals(y, sel, col))
            q = values["relative_to_visible"] = values["new_vs_old"] / values["visible"]
            denied = values["relative_to_no_access"] = values["new_vs_old"] / values["no_access"]
            triple = values["ratio_of_interactions"] = denied * values["visible_no_access"] / values["visible"]
            r[key] = {k: ci(v) for k, v in values.items()}
            print(
                where,
                k,
                key,
                "vs recent",
                np.round(ci(q), 3),
                "vs off",
                np.round(ci(denied), 3),
                "vs both",
                np.round(ci(triple), 3),
            )
    dump("relative_" + where, result)


if __name__ == "__main__":
    for x in ["craftax", "maze"]:
        run(x)
