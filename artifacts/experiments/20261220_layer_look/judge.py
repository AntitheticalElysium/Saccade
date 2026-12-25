"""Pair at the game level after integrating all crop probabilities within fit."""

from pathlib import Path
import sys, json
import numpy as np
from scipy.special import softmax

ROOT = Path(__file__).resolve().parent
RUN = ROOT / "run"
sys.path.insert(0, str(ROOT.parent / "20261220_eye_decision"))
import compare as E

SEEDS = range(9217, 9220)


def write(key, value):
    (ROOT / f"{key}.json").write_text(json.dumps(value, indent=1, allow_nan=False) + "\n")


def choices(name, tag="on"):
    return np.stack(
        [
            softmax(np.load(RUN / f"{name}{seed}_scores.npz")[tag].astype(float).sum(-1) / 0.125, axis=-1)
            for seed in SEEDS
        ]
    )


def policies(coupled=False):
    d = {name: choices(name) for name in ("layer", "plain", "last")}
    for t in ["off", "reverse", "late"]:
        d[t] = choices("layer", t)
    d.update(published=E.q[None], uniform=E.unif[None])
    if coupled:
        d.update(
            intent=choices("intent"),
            control=choices("control"),
            wrong=choices("intent", "wrong"),
            mean=choices("intent", "mean"),
        )
    for v in d.values():
        assert np.isfinite(v).all() and (v >= 0).all()
        np.testing.assert_allclose(v.sum(-1), 1, atol=2.0e-6)
    return d


baseline = [("layer", k) for k in ["plain", "last", "off", "reverse", "late", "uniform", "published"]] + [
    ("last", "plain"),
    ("plain", "uniform"),
    ("plain", "published"),
]
comms = [("intent", k) for k in ["control", "wrong", "mean", "layer", "plain", "published"]] + [
    ("control", "layer")
]


def paired(tag, measures, pairs):
    data = {"episode": E.ep, "pairs": np.array([a + "_vs_" + b for a, b in pairs])}
    out = {k: {} for k in data["pairs"]}
    for key, (z, mask) in measures.items():
        x = np.stack([np.broadcast_to(z[a] - z[b], (3, len(E.ep))) for a, b in pairs])
        values = x.mean(1).T
        data[key] = values[mask].astype("f")
        data[key + "_mask"] = mask
        games, g, c = np.unique(E.ep[mask], return_inverse=True, return_counts=True)
        num = np.zeros((len(c), len(pairs)))
        np.add.at(num, g, values[mask])
        rng = np.random.default_rng(352109)
        ww = []
        for _ in range(20):
            w = rng.multinomial(len(c), np.full(len(c), 1 / len(c)), 500).astype(float)
            ww.append(w @ num / (w @ c)[:, None])
        alpha = 0.025 if key in ("joint", "visual") else 0.05
        ci = np.quantile(np.concatenate(ww), [alpha / 2, 1 - alpha / 2], axis=0)
        seeds = x[:, :, mask].mean(-1)
        for j, (a, b) in enumerate(pairs):
            out[a + "_vs_" + b][key] = dict(
                n=int(mask.sum()),
                games=len(games),
                coverage=1 - alpha,
                delta=[float(values[mask, j].mean()), *ci[:, j].tolist()],
                fits=seeds[j].tolist(),
                left=float(z[a][:, mask].mean()),
                right=float(z[b][:, mask].mean()),
            )
    write(tag, out)
    np.savez_compressed(ROOT / f"{tag}.npz", **data)
    return out


def one(coupled):
    p = policies(coupled)
    pairs = comms if coupled else baseline
    metrics = {}
    for k in [
        "visual",
        "visual_a",
        "visual_b",
        "joint",
        "visual_return",
        "changed",
        "death",
        "continued",
        "reward",
        "zombie",
        "skeleton",
        "expert",
        "judge",
        "pay",
        "pay_all",
    ]:
        v, use = E.metrics[k]
        metrics[k] = ({n: np.einsum("snw,nw->sn", q, v) for n, q in p.items()}, use)
    name = "feedback" if coupled else "gaze"
    out = paired(name, metrics, pairs)
    extra = {}
    for k, (a, b) in zip(out, pairs):
        aa, bb = p[a][:, E.ordinary], p[b][:, E.ordinary]
        tv = 0.5 * np.abs(aa - bb).sum(2)
        extra[k] = dict(
            tv=tv.mean(1).tolist(), different_favorite=(aa.argmax(2) != bb.argmax(2)).mean(1).tolist()
        )
        print(
            k,
            *[
                ("%.7f" % out[k][u]["delta"][0])
                + ("*" if out[k][u]["delta"][1] * out[k][u]["delta"][2] > 0 else "")
                for u in ("visual", "joint", "changed", "death", "pay")
            ],
            round(float(tv.mean()), 4),
            flush=True,
        )
    write(name + "_shifts", extra)


if __name__ == "__main__":
    one("feedback" in sys.argv)
