"""Compare exact pixels and the teacher's recognition threshold on the same decisions."""

from paired import D, G, dump, load, np, estimate
from cue_design import Z


def main():
    out = {}
    for k in (1, 2):
        f = load("maze", k, "motor")
        z = f["rows"]
        names = f["names"].tolist()
        i, t, need, teacher = z[:, :4].astype(int).T
        know = Z["known"][i, t] & (teacher < 6)
        repeated = Z["y_ever"][i, t] > 0
        m = Z["area"][i, t]
        ids = np.searchsorted(np.unique(i), i) // 2
        choices = z[:, 4 + len(names) :]
        v = (choices == teacher[:, None]) * 1.0
        cover = out[str(k)] = {}
        for key, a in [("zero", Z["age"][i, t]), ("low", Z["since25"][i, t])]:
            cut = (a >= 65) & know
            extra = cut & (Z["age"][i, t] < 65)
            shared = set.intersection(
                *[
                    set(p for p in np.unique(i) if ((i == p) & cut & pred).sum() > 20)
                    for pred in (repeated, ~repeated)
                ]
            )
            for tag, h in (
                ("paid", cut & repeated),
                ("first", cut & ~repeated),
                ("shared_paid", cut & repeated & np.isin(i, list(shared))),
                ("shared_first", cut & ~repeated & np.isin(i, list(shared))),
                ("extra", extra),
                ("extra_paid", extra & repeated),
            ):
                if not h.any():
                    continue
                report = cover[f"{key}_{tag}"] = dict(
                    n=int(h.sum()), worlds=int(len(np.unique(i[h]))), visible=int((m[h] > 0).sum())
                )
                x = {"accuracy": v[:, 0], **{n: v[:, 0] - v[:, j] for j, n in enumerate(names) if j}}
                report.update(dict(zip(x, estimate([s[h] for s in x.values()], ids[h]))))
                report["positive"] = sum(
                    int(x["another world's"][h & (i == u)].mean() > 0) for u in np.unique(i[h])
                )
                if tag in ("paid", "first", "extra", "extra_paid"):
                    print(
                        k,
                        key,
                        tag,
                        report["n"],
                        report["worlds"],
                        report["positive"],
                        "seen",
                        report["visible"],
                        "swap",
                        np.round(100 * np.array(report["another world's"]), 2),
                        "no belief",
                        np.round(100 * np.array(report["without belief"]), 2),
                    )
    dump("thresholds", out)


if __name__ == "__main__":
    main()
