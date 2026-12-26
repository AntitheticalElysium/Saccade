"""Held-out agency comparisons. Preserve game as sampling unit across both goals, arms and seeds."""

import json, sys, numpy as np
from pathlib import Path
from scipy.special import log_softmax

D = Path(__file__).resolve().parent
R = D / "run"
sys.path.insert(0, str(D.parent / "20261226_memory_review"))
from paired import estimate


def summarize(directory, save):
    path = R / directory
    cases = [dict(np.load(p)) for p in sorted(path.glob("map_*.npz"))]
    labels = cases[0]["names"].tolist()
    for z in cases:
        assert z["names"].tolist() == labels
    raw = np.concatenate([z["inputs"] for z in cases], 1)
    outputs = np.concatenate([z["pred"] for z in cases], 1)
    assert np.isfinite(outputs).all()
    names = list(dict.fromkeys(v.split("_", 2)[2] for v in labels))
    seeds = list(dict.fromkeys("_".join(v.split("_", 2)[:2]) for v in labels))
    for s in seeds:
        assert all(s + "_" + n in labels for n in names)
    ks = np.array([[labels.index(s + "_" + n) for n in names] for s in seeds])
    ref = names.index("packed" if "packed" in names else "parallel")
    maze = len(raw) == 2
    q, t, best, need = raw[0, :, :4].T.astype(int)
    z = outputs[:, :, ks]
    y = z[..., 0, :]
    g = z[..., 1, :]
    choices = y.argmax(-1)
    valid = best < y.shape[-1]
    awake = np.ones_like(valid)

    def ll(h, cmd):
        return np.take_along_axis(log_softmax(h.astype(float), -1), cmd[:, None, None, None].clip(0, y.shape[-1] - 1), -1)[..., 0]

    if not maze:
        m = np.load(D.parent / "20261226_memory_review/craftax_metadata.npz")
        h = m["clock"].astype(int)
        back = np.full((len(h), h.max() + 2), -1)
        back[np.arange(len(h))[:, None], h] = np.arange(h.shape[1])
        ix = back[q, t]
        awake = (ix >= 0) & ~m["sleep"][q, ix]
    panels = dict(all=valid & awake, old=(need == 0) & awake, recent=(need == 1) & awake)
    if maze:
        shown = raw[0, :, 5] == 0
        known = raw[0, :, 4] > 0
        hidden = known & (raw[0, :, 5] >= 65)
        paid = raw[0, :, 6] > 0
        panels.update(
            visible=shown & valid,
            away=hidden & valid,
            old_unpaid=hidden & ~paid & valid,
            old_paid=hidden & paid & valid,
            search=~known & valid,
        )
    else:
        turn = (m["prev"][q, ix] != best) & np.isin(best, [1, 2, 3, 4]) & np.isin(m["prev"][q, ix], [1, 2, 3, 4])
        panels.update(turn=turn & awake & valid, old_turn=turn & awake & (need == 0), nonmove=valid & awake & (best >= 5))
    data = dict(
        accuracy=choices[0] == best[:, None, None],
        nll=-ll(y[0], best),
        before=g[0].argmax(-1) == best[:, None, None],
        before_loss=-ll(g[0], best),
        changed=choices[0] != g[0].argmax(-1),
    )
    out = dict(maps=len(cases), names=names, seeds=seeds)
    raw_norms = np.concatenate([q["norms"][0] for q in cases], 0)
    metrics = ["pre_norm", "post_norm", "correct_over_pre", "change_over_pre", "cosine"]
    out["vectors"] = {n: dict(zip(metrics, raw_norms[valid & awake][:, ks[:, j]].mean((0, 1)))) for j, n in enumerate(names)}

    def tally(values, selections):
        for name, use in selections.items():
            if not use.any():
                continue
            ids = q[use]
            stats = out[name] = dict(sites=int(use.sum()), games=len(np.unique(ids)), scores={})
            for label, measure in values.items():
                x = measure[use].astype(float)
                diff = x - x[:, :, ref : ref + 1]
                p = np.concatenate([x, diff], -1)
                agg = np.array(estimate(p.mean(1).T, ids))
                base, delta = np.split(agg, 2)
                stats["scores"][label] = {
                    k: dict(val=a, change=b, seeds=v) for k, a, b, v in zip(names, base, delta, x.mean(0).T)
                }

    tally(data, panels)
    if maze:
        assert np.array_equal(raw[0, :, :2], raw[1, :, :2])
        alt = raw[1, :, 2].astype(int)
        differ = (
            (best != alt) & (raw[0, :, 7] != raw[1, :, 7]) & valid & (alt < y.shape[-1]) & (raw[0, :, 4] > 0) & (raw[1, :, 4] > 0)
        )
        u, v = choices
        a = best[:, None, None]
        b = alt[:, None, None]
        same = (u == a) & (v == b)
        directed = 0.5 * ((u == a) * 1.0 + (v == b) - (v == a) - (u == b))
        contrast = 0.5 * (ll(y[0], best) - ll(y[0], alt) + ll(y[1], alt) - ll(y[1], best))
        pl = raw[:, :, 5] >= 65
        old = differ & pl.all(0)
        with_visible = differ & ((pl[0] & (raw[1, :, 5] == 0)) | (pl[1] & (raw[0, :, 5] == 0)))
        zero = (raw[:, :, 6] == 0).all(0)
        # Independently verify how many are literally invisible in the source segmentation.
        truly = np.zeros(len(q), bool)
        md = np.load(D.parent / "20261226_memory_review/maze_metadata.npz")
        for i in np.unique(q):
            g0, j = md["g"][i], md["j"][i]
            with np.load(Path.home() / f".cache/saccade_runs/20261223_maze_judge/raw/raw-{g0:05d}.npz") as f:
                s = f[f"{j}_shown_pixels"]
            age = np.arange(len(s))[:, None] - np.maximum.accumulate(np.where(s > 0, np.arange(len(s))[:, None], -1), 0)
            it = q == i
            truly[it] = (age[t[it][None, :], raw[:, it, 7].astype(int)] >= 65).all(0)
        tally(
            dict(both=same, switch=u != v, directed=directed, margin=contrast, one=0.5 * ((u == a) * 1.0 + (v == b))),
            dict(
                pairs=old,
                pairs_zero=old & zero,
                pairs_paid=old & ~zero,
                pairs_visible=with_visible,
                pairs_strict=old & truly,
                pairs_same_reward=old & truly & (raw[0, :, 8] > 0),
            ),
        )
    for k, metrics in [
        ("all", ["accuracy", "nll"]),
        ("old", ["accuracy", "nll"]),
        ("pairs", ["both", "switch", "directed"]),
        ("pairs_strict", ["both"]),
        ("pairs_visible", ["both"]),
    ]:
        if k in out:
            print(k, out[k]["sites"], out[k]["games"])
            for v in metrics:
                print(v, [(a, round(b["val"][0], 5)) for a, b in out[k]["scores"][v].items()])
    (D / (save + ".json")).write_text(json.dumps(out, indent=1, allow_nan=False, default=lambda x: x.tolist()) + "\n")


if __name__ == "__main__":
    summarize(sys.argv[1], sys.argv[2])
