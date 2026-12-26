"""Development of the same-world advantage, holding the reward and encounter subset fixed."""

from paired import load, estimate, bootstrap, ci, dump, D, np
from cue_design import Z


def study():
    early = load("maze", 1, "motor")
    late = load("maze", 2, "motor")
    r = late["rows"]
    np.testing.assert_array_equal(early["rows"][:, :2], r[:, :2])
    i, t = r[:, :2].astype(int).T
    ok = Z["known"][i, t] & (Z["age"][i, t] >= 65) & (r[:, 3] < 6)
    np.testing.assert_array_equal(early["rows"][ok, 3], r[ok, 3])
    matched = Z["y_ever"][i, t] > 0
    groups = np.searchsorted(np.unique(i), i) // 2
    shared = np.intersect1d(i[ok & matched], i[ok & ~matched])
    sets = {"unique": ok, "in_both": ok & np.isin(i, shared)}
    result = {}
    for title, sel in sets.items():
        scores = {}
        for label, raw in (("early", early), ("late", late)):
            ns = raw["names"].tolist()
            col = raw["rows"][:, 4 + len(ns) :]
            own = (col[:, 0] == r[:, 3]) * 1.0
            scores[label] = dict(
                accuracy=own,
                swap=own - (col[:, 1] == r[:, 3]),
                direct=own - (col[:, 2] == r[:, 3]),
                recent=own - (col[:, 3] == r[:, 3]),
            )
        scores["change"] = {n: v - scores["early"][n] for n, v in scores["late"].items()}
        d = result[title] = {}
        b = groups[sel]
        pairs = np.unique(b)
        both = bootstrap(len(pairs))
        for k, v in scores.items():
            d[k] = {}
            for col, vals in v.items():
                p = d[k][col] = {}
                results = []
                for tag, on in (("paid", sel & matched), ("other", sel & ~matched)):
                    num = np.bincount(groups[on], vals[on], minlength=24)[pairs]
                    den = np.bincount(groups[on], minlength=24)[pairs]
                    dr = both @ den
                    results.append((both @ num) / np.where(dr > 0, dr, np.nan))
                    p[tag] = estimate([vals[on]], groups[on])[0]
                diff = results[0] - results[1]
                p["extra"] = ci(diff[np.isfinite(diff)])
            if k == "change":
                for col in v:
                    print(
                        title,
                        col,
                        "gain on paid",
                        np.round(np.array(d[k][col]["paid"]) * 100, 3),
                        "extra gain over others",
                        np.round(np.array(d[k][col]["extra"]) * 100, 3),
                    )
    dump("prior_pay_progress", result)


if __name__ == "__main__":
    study()
