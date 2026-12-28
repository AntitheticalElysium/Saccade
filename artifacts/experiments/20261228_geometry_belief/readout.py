"""Paired uncertainty for controls on the same development mazes. Average over readout starts."""

from pathlib import Path
import json, sys
import numpy as np
from scipy.stats import rankdata
import decode as P
from survey import PICK, THETA

HOME = Path(__file__).parent
A = P.OUT


def auc(y, z):
    y = y.astype(bool)
    n = y.sum()
    return float((rankdata(z)[y].sum() - n * (n + 1) * 0.5) / max(1, n * (len(y) - n)))


def norm(z):
    return z / np.linalg.norm(z, axis=-1, keepdims=True).clip(min=1.0e-8)


def summarize(z, extra=()):
    kdev = [2, 3, 4, 5]
    d, _, _ = P.targets(kdev)
    g, _, _ = P.targets(P.GROUPS[:10])
    M = len(d["size"])
    draws = np.random.default_rng(8217).integers(0, M, (4000, M))

    def ratio(x, n):
        out = x[draws].sum(1) / n[draws].sum(1).clip(min=1)
        return [float(x.sum() / n.sum().clip(min=1)), *np.quantile(out, [0.025, 0.975]).tolist()]

    def load(mode):
        with np.load(A / f"read{z}-{mode}.npz") as f:
            return f["pred"].astype(np.float64)

    models = {"belief": load("belief")}
    for tag in ("history", *P.FEATURES, *extra):
        if tag not in models:
            models[tag] = load(tag)
    reference = models["belief"]
    assert reference.shape == (len(P.SEEDS), M, 125, 82)

    def constant():
        # Offset-conditional averages by size computed on TRAIN alone.
        ans = np.zeros_like(reference)
        for size in [9, 15]:
            take = g["size"] == size
            out = d["size"] == size
            mean = lambda x, r: np.sum((x * r)[take], (0, 1)) / np.sum(r[take], (0, 1)).clip(min=1)
            w = mean(g["wall"], g["ok"]).clip(0.01, 0.99)
            ans[:, out, :, :48] = np.log(w / (1.0 - w))
            obj = np.concatenate([g["direction"], np.log1p(g["distance"])[..., None] / 3], -1)
            ans[:, out, :, 48:66] = mean(obj, g["known"][..., None]).reshape(-1)
            ans[:, out, :, 66:] = mean(g["path"], g["win"][..., None]).reshape(-1)
        return ans

    models["offset"] = constant()
    allowed = d["known"]
    strong = d["pixels"] >= 25
    hidden = allowed & (d["when"] >= 65) & (d["when"] < 2000)
    other = np.arange(6) != d["goal"][..., None]
    masks = {
        "visible": strong & allowed,
        "recent_hidden": allowed & (d["when"] >= 1) & (d["when"] < 9),
        "medium": allowed & (d["when"] >= 9) & (d["when"] < 65),
        "old": hidden,
        "old_nongoal": hidden & other,
        "old_goal": hidden & ~other,
        "past256": hidden & (d["when"] > 256),
        "unseen": (d["when"] >= 2000) & d["present"],
    }
    rear = np.cos(THETA) < -0.45
    history = (d["witness"] >= 65) & (d["witness"] < 2000)
    terrain = {
        "wall_visible": (d["witness"] == 0) & (~rear) & d["ok"],
        "wall_rear": d["ok"] & rear,
        "wall_old": d["ok"] & history & rear,
        "wall_recent": d["ok"] & (d["witness"] > 0) & (d["witness"] < 9) & rear,
        "wall_outside": d["ok"] & history & rear & (d["escape"] >= 65),
        "wall_unseen": d["ok"] & rear & (d["witness"] >= 2000),
    }
    data = {}

    def assign(name, p, eligible):
        # dimensions [seed, maze, time, optional item]
        assert p.shape[1:] == eligible.shape, (name, p.shape, eligible.shape)
        numer = (p * eligible).reshape(len(p), M, -1).sum(2)
        denom = eligible.reshape(M, -1).sum(1)
        if name not in data:
            data[name] = (denom, {})
        assert np.array_equal(data[name][0], denom)
        data[name][1][model] = numer

    r, c = np.triu_indices(6, 1)
    sparse = (d["direction"][:, :, r] * d["direction"][:, :, c]).sum(-1) < 0.5
    pair = hidden[:, :, r] & hidden[:, :, c] & sparse
    aucs = {}
    for model, x in models.items():
        y = d["wall"]
        raw = x[..., :48]
        ce = np.logaddexp(0, raw) - raw * y
        aucs[model] = {}
        for task, mask in terrain.items():
            assign(task, ce, mask)
            if mask.sum():
                aucs[model][task] = np.mean([auc(y[mask], scores[mask]) for scores in raw])
        pred = x[..., 48:66].reshape(*x.shape[:-1], 6, 3)
        u = norm(pred[..., :2])
        cosine = (u * d["direction"]).sum(-1)
        error = np.rad2deg(np.arccos(cosine.clip(-1, 1)))
        dist = np.abs(pred[..., 2] * 3 - np.log1p(d["distance"]))
        for name, mask in masks.items():
            assign(name + "_cos", cosine, mask)
            assign(name + "_deg", error, mask)
            assign(name + "_logrange", dist, mask)
        product = ((u[:, :, :, r] - u[:, :, :, c]) * (d["direction"][:, :, r] - d["direction"][:, :, c])).sum(
            -1
        )
        win = (product > 1.0e-8) + 0.5 * (np.abs(product) <= 1.0e-8)
        assign("paired", win, pair)
        assign("paired_nongoal", win, pair & other[:, :, r] & other[:, :, c])
        past = x[..., 66:].reshape(*x.shape[:-1], 4, 4)
        est = past[..., :2] * d["scale"][:, None]
        dot = (norm(past[..., 2:]) * d["path"][..., 2:]).sum(-1)
        e = np.linalg.norm(est - d["motion"], axis=-1)
        da = np.rad2deg(np.arccos(dot.clip(-1, 1)))
        for j, a in enumerate(P.STEPS):
            assign("distance_" + str(a), e[..., j], d["win"][..., j])
            assign("angle_" + str(a), da[..., j], d["win"][..., j])
    doc = dict(mazes=M, probes=list(models), epochs=P.SEEDS, results={}, AUC=aucs)
    for name, (n, y) in data.items():
        res = doc["results"][name] = dict(items=int(n.sum()), worlds=int((n > 0).sum()))
        for model, values in y.items():
            res[model] = dict(
                value=ratio(values.mean(0), n),
                by_seed=(values.sum(1) / max(1.0, n.sum())).tolist(),
                vs_belief=ratio((values - y["belief"]).mean(0), n),
            )
        if name in (
            "wall_visible",
            "wall_old",
            "wall_recent",
            "wall_rear",
            "old_deg",
            "visible_deg",
            "old_nongoal_deg",
            "old_goal_deg",
            "paired_nongoal",
            "paired",
            "distance_64",
            "angle_64",
        ):
            print(name, int(n.sum()), {q: round(res[q]["value"][0], 4) for q in models})
    fn = HOME / (f"native{z}" + ("_plus" if extra else "") + ".json")
    fn.write_text(json.dumps(doc, indent=1, allow_nan=False, default=float) + "\n")
    return doc


if __name__ == "__main__":
    summarize(int(sys.argv[1]), sys.argv[2:])
