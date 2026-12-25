"""Regrade stored interventions and test order loss in a commutative location summary."""

from pathlib import Path
import numpy as np, sys, json

R = Path(__file__).resolve().parent
P = R.parent
sys.path.insert(0, str(P / "20261218_phase2"))
import layout

layout.RUN = Path.home() / ".cache/saccade_runs/20261218_request_context/data"


def main():
    z = np.load(P / "20261218_request_context/predictions.npz")
    rows = []
    for world in range(216, 312):
        g, l = divmod(world, 24)
        meta = layout.lane(g, l)
        ind, truth = layout.inventory(meta)
        take = lambda k: z[f"{world}/p_{k}"]
        names = take("arms").tolist()
        hard = take("hard")
        for i in np.flatnonzero(take("tag") == "change"):
            t, c, target = [int(take(k)[i]) for k in ("t", "c", "cls")]
            assert truth["witness"][t, c] and target == meta["packed"][t, c]

            def acc(name):
                ix = (
                    [names.index(name + str(j)) for j in (0, 1)] if name not in names else [names.index(name)]
                )
                return (hard[i, ix] == target).mean()

            start = ind["a"][t, c]
            n = ind["amount"][t, c]
            assert n == take("source_n")[i]
            ts, cell = divmod(ind["src"][start : start + n], 81)
            assert ((ts <= t - 5) | (meta["life"][ts] < meta["life"][t])).all()
            tiles = meta["packed"][ts, cell]
            tiles = tiles[tiles < 32]
            assert tiles[-1] == target
            hist = np.bincount(tiles, minlength=32)
            assert np.array_equal(hist, np.bincount(tiles[::-1], minlength=32))
            win = hist == hist.max()
            row = dict(
                world=world,
                t=t,
                slot=c,
                total=n,
                clear=len(tiles),
                different=tiles[0] != tiles[-1],
                minor=hist[target] / len(tiles) < 0.05,
                majority=win[target] / win.sum(),
                share=hist[target] / len(tiles),
                left=tiles[0],
                right=tiles[-1],
            )
            for label, key in [
                ("factual", "request_context"),
                ("flip", "request_context_flip"),
                ("sham", "request_context_sham"),
                ("latest", "latest"),
                ("mean", "mean"),
                ("absent", "empty"),
            ]:
                row[label] = acc(key)
            rows.append(row)
    cols = {k: np.asarray([q[k] for q in rows]) for k in rows[0]}
    assert len(rows) == 576 and len(set(cols["world"])) == 96
    np.savez_compressed(R / "chronology.npz", **cols)
    out = {}
    rg = np.random.default_rng(8490)
    w = rg.multinomial(96, np.full(96, 1 / 96), 10000)
    for key, sel in [("all", cols["total"] > 0), ("ambiguous", cols["different"]), ("few", cols["minor"])]:
        summary = dict(cases=int(sel.sum()))
        for k in ["factual", "flip", "sham", "mean", "latest", "different", "majority", "share", "absent"]:
            summary[k] = float(cols[k][sel].mean())
        ix = cols["world"][sel] - 216
        dif = (cols["sham"] - cols["flip"])[sel]
        q = (w @ np.bincount(ix, weights=dif, minlength=96)) / (w @ np.bincount(ix, minlength=96)).clip(1)
        summary["sham-flip"] = [float(dif.mean()), *np.quantile(q, [0.0125, 0.9875]).tolist()]
        out[key] = summary
    print(out["all"], flush=True)
    (R / "chronology.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
