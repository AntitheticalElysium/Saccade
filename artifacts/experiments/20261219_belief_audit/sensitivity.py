"""Read the privileged single-interaction probe independently, always separating unseen draws."""

from archive import ROOT, RUN, NATIVE, save, decode, digit, Boot
import numpy as np
import sys


def report():
    if "--raw" in sys.argv:
        worlds = np.unique(np.load(ROOT / "counters.npz")["world"])[:8]
        packets = [dict(np.load(RUN / f"destination{i}.npz")) for i in worlds]
        assert all(np.array_equal(z["arms"], packets[0]["arms"]) for z in packets)
        d = {k: np.concatenate([z[k] for z in packets]) if k != "arms" else packets[0][k] for k in packets[0]}
        np.savez_compressed(ROOT / "delivery.npz", **d)
    else:
        d = dict(np.load(ROOT / "delivery.npz"))
    dec = decode()
    p = d["pred"]
    guess = digit(dec, d["slot"], p)
    assert np.array_equal(digit(dec, d["slot"], d["truth"]), d["after"])
    correct = guess == d["after"][:, None, None]
    sq = ((p - d["truth"][:, None, None, :]).astype(float) ** 2).mean(-1)
    native = np.minimum(9, d["before"] + np.array([NATIVE[k] for k in d["tag"]]))
    a = d["arms"].tolist()
    result = dict(n=len(d["t"]), source_gazed=int(d["gazed"].sum()), worlds=np.unique(d["world"]), stats={})
    for k, v in d.items():
        if v.ndim == 1 and v.dtype.kind == "f":
            result["stats"][k] = dict(
                finite=int(np.isfinite(v).sum()),
                distribution=np.nanpercentile(v, [0, 10, 50, 90, 100]),
                mean=np.nanmean(v),
            )
    for name, keep in [
        ("all", d["t"] >= 0),
        ("conflict", native != d["after"]),
        ("ordinary", native == d["after"]),
        ("drink", d["tag"] == "drink"),
        ("cow", d["tag"] == "cow"),
    ]:
        if not keep.any():
            continue
        for label, sel in [("directed", slice(0, 1)), ("held", slice(1, None))]:
            entry = result[name + "_" + label] = dict(n=int(keep.sum()))
            b = Boot(d["world"][keep])
            for i, k in enumerate(a):
                gains = (correct[keep, i, sel].astype(float) - correct[keep, 0, sel]).mean(1)
                err = (sq[keep, i, sel] - sq[keep, 0, sel]).mean(1)
                entry[k] = dict(
                    accuracy=float(correct[keep, i, sel].mean()),
                    mse=float(sq[keep, i, sel].mean()),
                    change=float((guess[keep, i, sel] != guess[keep, 0, sel]).mean()),
                    acc_delta=b.estimate(gains),
                    mse_delta=b.estimate(err),
                )
            for first, second in [
                ("aim", "random"),
                ("aim10", "random10"),
                ("force", "alter"),
                ("force", "wrong"),
            ]:
                i, j = a.index(first), a.index(second)
                entry[first + "-" + second] = dict(
                    change=float((guess[keep, i, sel] != guess[keep, j, sel]).mean()),
                    acc_delta=b.estimate(
                        (correct[keep, i, sel].astype(float) - correct[keep, j, sel]).mean(1)
                    ),
                    mse_delta=b.estimate((sq[keep, i, sel] - sq[keep, j, sel]).mean(1)),
                )
    save("delivery", result)
    print(result["n"], result["source_gazed"])
    for k in ["all_held", "conflict_held", "all_directed"]:
        print(
            k,
            {
                a: (round(b["accuracy"], 4), round(b["mse"], 5))
                for a, b in result[k].items()
                if isinstance(b, dict) and "accuracy" in b
            },
        )


if __name__ == "__main__":
    report()
