"""Paired audit of frozen physical forecasts. Keep all correlated draws and both fits inside a world."""

from pathlib import Path
import sys
import numpy as np
import json

ROOT = Path(__file__).resolve().parent
RUN = ROOT / "run"
SRC = ROOT.parent / "20261218_request_context"


def combine(name, prefix):
    path = ROOT / (name + ".npz")
    if "--raw" not in sys.argv:
        return dict(np.load(path))
    rows = [dict(np.load(RUN / f"{prefix}{w}.npz")) for w in range(216, 312)]
    assert all(np.array_equal(v["arms"], rows[0]["arms"]) for v in rows)
    if name == "events":
        events = [dict(np.load(RUN / f"events{g}.npz")) for g in range(9, 13)]
        assert max(np.max(f["errors"]) for f in events) == 0
    d = {k: np.concatenate([row[k] for row in rows]) if k != "arms" else rows[0][k] for k in rows[0]}
    np.savez_compressed(path, **d)
    return d


class Estimates:
    def __init__(self, world):
        _, self.w = np.unique(world, return_inverse=True)
        self.n = self.w.max() + 1
        self.weight = np.random.default_rng(573021).multinomial(
            self.n, np.full(self.n, 1 / self.n), size=10000
        )

    def paired(self, sel, y, den=None):
        w = self.w[sel]
        n = np.bincount(w, weights=None if den is None else den[sel], minlength=self.n)
        yy = np.bincount(w, weights=y[sel], minlength=self.n)
        total = self.weight @ n
        sim = (self.weight @ yy)[total > 0] / total[total > 0]
        return dict(value=float(yy.sum() / n.sum()), ci=np.quantile(sim, [0.025, 0.975]).tolist())


def events():
    d = combine("events", "scored")
    at = d["tag"] == "anchor"
    assert at.sum() == 1 and d["world"][at][0] == 273
    alln = d["arms"].tolist()
    names = list(dict.fromkeys(k.rstrip("01") for k in alln))
    scores = {}
    for name in names:
        cols = [i for i, k in enumerate(alln) if k.rstrip("01") == name]
        v = d["score"][:, cols].astype(float)
        assert np.isfinite(v).all()
        assert np.all(v[:, :, :, 3] > 1e-6)

        def avg(t):
            return t.mean((1, 2))

        scores[name] = {
            "mse": avg(v[:, :, :, 4]),
            "map": avg(v[:, :, :, 0]),
            "near_other": avg(v[:, :, :, 1] > 0.5),
            "orthogonal": avg(v[:, :, :, 2]),
            "hud": avg(v[:, :, :, 5]),
            "direction": avg(v[:, :, :, 1]),
            "correct": avg(v[:, :, :, 7]) / d["den"],
            "at_least_one": (v[:, :, :, 1] > 0.5).any((1, 2)),
            "tails": avg(v[:, :, :, 4] > 0.1),
            "mse0": v[:, 0, :, 4].mean(1),
            "mse1": v[:, -1, :, 4].mean(1),
        }
    out = {}
    for name, mask in [(t, d["tag"] == t) for t in np.unique(d["tag"])] + [
        ("dim_on", (d["light"] < 0.5) & (d["tag"] == "on")),
        ("bright_on", (d["light"] >= 0.5) & (d["tag"] == "on")),
    ]:
        res = out[str(name)] = dict(
            n=int(mask.sum()),
            worlds=len(np.unique(d["world"][mask])),
            max_returning=int(d["visible"][mask].max()),
            levels={k: {field: float(y[mask].mean()) for field, y in v.items()} for k, v in scores.items()},
        )
        if name == "anchor":
            continue
        calc = Estimates(d["world"][mask])
        diff = res["contrasts"] = {}
        for arm, base in [
            ("request_context", "empty"),
            ("request_context", "refine"),
            ("request_context", "no_belief"),
            ("request_context", "softmax_no_belief"),
            ("request_context", "identity"),
            ("request_context", "first"),
            ("request_context", "later"),
            ("identity", "empty"),
            ("latest_adapter", "latest"),
            ("no_belief", "empty"),
        ]:
            diff[arm + "-" + base] = {
                key: calc.paired(slice(None), (scores[arm][key] - scores[base][key])[mask])
                for key in ["mse", "map", "orthogonal", "near_other", "tails", "correct"]
            }
        sel = scores["request_context"]["mse"] > scores["empty"]["mse"]
        res["worlds_worse"] = int(len(np.unique(d["world"][mask & sel])))
        sc = scores["request_context"]["at_least_one"]
        res["worlds_miss"] = int(len(np.unique(d["world"][mask & sc])))
    (ROOT / "events.json").write_text(json.dumps(out, indent=1, allow_nan=False) + "\n")
    return out


def transfer():
    d = combine("transfer", "controls")
    y = dict(np.load(SRC / "predictions.npz"))
    old = {k: np.concatenate([y[f"{w}/p_{k}"] for w in range(216, 312)]) for k in d if k != "arms"}
    cols = y["216/p_arms"].tolist()
    for k in ["world", "t", "tag", "cls", "c", "den_all"]:
        assert np.array_equal(d[k], old[k])
    arms = d["arms"].tolist()
    names = [
        "request_context",
        "no_belief",
        "empty",
        "refine",
        "latest",
        "identity",
        "plain_identity",
        "latest_adapter",
        "support",
    ]
    out = {}
    calc = Estimates(d["world"])

    def get(name, metric):
        x, idx = (d, arms) if name + "0" in arms else (old, cols)
        off = [j for j, n in enumerate(idx) if name == n.rstrip("01")]
        assert len(off)
        return x[metric][:, off].astype(float)

    for tag in ["ordinary", "change", "occluded", "stable", "once"]:
        m = d["tag"] == tag
        correct = {}
        mse = {}
        den = d["den_all"] if tag == "ordinary" else None
        tab = out[tag] = {}
        for name in names:
            success = (
                get(name, "hits_all") if tag == "ordinary" else (get(name, "hard") == d["cls"][:, None, None])
            )
            error = get(name, "allmse" if tag == "ordinary" else "mse")
            correct[name] = success.mean((1, 2))
            mse[name] = error.mean((1, 2))
            tab[name] = dict(acc=calc.paired(m, correct[name], den), error=calc.paired(m, mse[name]))
        for arm, base in [
            ("identity", "request_context"),
            ("plain_identity", "no_belief"),
            ("support", "request_context"),
            ("latest_adapter", "latest"),
            ("identity", "refine"),
            ("identity", "latest"),
        ]:
            tab[arm + "-" + base] = dict(
                acc=calc.paired(m, correct[arm] - correct[base], den),
                error=calc.paired(m, mse[arm] - mse[base]),
            )
    (ROOT / "transfer.json").write_text(json.dumps(out, indent=1, allow_nan=False) + "\n")
    return out


if __name__ == "__main__":
    if "--transfer" in sys.argv:
        tab = transfer()
        for k, v in tab.items():
            print(k, {m: round(x["acc"]["value"], 4) for m, x in v.items()})
    else:
        tab = events()
        for k, v in tab.items():
            print(k, v["n"], {m: round(x["mse"], 4) for m, x in v["levels"].items()})
