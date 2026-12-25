"""Independent reconstruction from committed predictions. No weights and no execution of the author analysis."""

from pathlib import Path
import json
import numpy as np

ROOT = Path(__file__).resolve().parent
SRC = ROOT.parent / "20261218_request_context"
OLD = ROOT.parent / "20261218_phase2"


def main():
    saved = dict(np.load(SRC / "predictions.npz"))
    ref = json.loads((SRC / "results.json").read_text())
    for seed in [1812, 1813]:
        log = json.loads((SRC / f"train_{seed}.json").read_text())
        prior = json.loads((OLD / f"train_{seed}.json").read_text())
        assert log["exposure"] == prior["exposure"] and log["updates"] == 1152
    components = {}
    for w in range(216, 312):
        d = {k.split("/")[1]: v for k, v in saved.items() if k.startswith(f"{w}/")}
        if (SRC / "run" / f"test_{w}.npz").exists():
            with np.load(SRC / "run" / f"test_{w}.npz") as raw:
                assert set(d) == set(raw.files)
                for k in d:
                    assert np.array_equal(raw[k], d[k])
        for key, array in d.items():
            if key.endswith("_arms"):
                if key in components:
                    assert components[key] == array.tolist()
                components[key] = array.tolist()
            elif key != "seconds":
                components.setdefault(key, []).append(array)
    z = {k: np.concatenate(v) if not k.endswith("_arms") else v for k, v in components.items()}
    out = {}
    for g in ["p", "b"]:
        assert np.all(np.isfinite(z[g + "_allmse"]))
    w = z["p_world"]
    o = z["p_tag"] == "ordinary"
    ch = z["p_tag"] == "change"
    draws = np.random.default_rng(63128521).multinomial(96, np.full(96, 1 / 96), 10000)

    def scores(name, field="accuracy", g="p"):
        names = z[g + "_arms"]
        keys = [name, name] if name in names else [name + "0", name + "1"]
        ix = [names.index(k) for k in keys]
        if field in ("accuracy", "both"):
            y = z[g + "_hard"][:, ix, :] == z[g + "_cls"][:, None, None]
            if g == "b":
                y = y[::2] & y[1::2]
        else:
            y = z[g + "_" + field][:, ix, :]
        return y.mean(2, dtype=np.float64)

    def summary(diff, mask, den=None, world=w):
        idx = world[mask] % 96
        values = np.bincount(idx, weights=diff[mask].mean(1), minlength=96)
        n = np.bincount(idx, weights=den[mask] if den is not None else None, minlength=96)
        dist = (draws @ values) / (draws @ n)
        q = np.quantile(dist, [0.05 / 6, 0.025, 0.05, 0.95, 0.975, 1 - 0.05 / 6])
        return dict(
            mean=float(values.sum() / n.sum()),
            low=float(q[2]),
            high=float(q[3]),
            ci=q[[1, 4]].tolist(),
            adj=q[[0, 5]].tolist(),
            seeds=(diff[mask].sum(0) / n.sum()).tolist(),
        )

    for k in ["refine", "ridge", "empty"]:
        m = summary(scores("request_context") - scores(k), ch)
        q = ref["primary"]["request_context-" + k]
        np.testing.assert_allclose(m["adj"], q["adjusted"])
        np.testing.assert_allclose(m["seeds"], q["seeds"])
        out[k] = m
    out["pairs"] = {}
    for a, b in [
        ("request_context", "no_belief"),
        ("no_belief", "softmax_no_belief"),
        ("no_belief", "refine"),
        ("no_belief", "latest"),
        ("no_belief", "prev_no_belief"),
        ("request_context", "request_context_recall"),
        ("no_belief", "no_belief_recall"),
        ("request_context_off", "request_context"),
        ("request_context", "latest"),
    ]:
        d = out["pairs"][a + "-" + b] = {}
        for label in ["change", "stable", "occluded", "once", "passive"]:
            d[label] = summary(scores(a) - scores(b), z["p_tag"] == label)
        d["unrelated"] = summary(scores(a, "hits_all") - scores(b, "hits_all"), ch, z["p_den_all"])
        d["ordinary"] = summary(scores(a, "hits_all") - scores(b, "hits_all"), o, z["p_den_all"])
        d["mse"] = summary(scores(a, "allmse") - scores(b, "allmse"), o)
        d["relative_upper"] = d["mse"]["high"] / float(scores(b, "allmse")[o].mean())
        d["target_error"] = summary(scores(a, "mse") - scores(b, "mse"), ch)
        d["rare"] = summary(
            scores(a) - scores(b),
            np.flatnonzero(ch)[
                np.where(
                    np.load(SRC / "fresh_cases.npz")["change"][:, 9]
                    / np.load(SRC / "fresh_cases.npz")["change"][:, 8]
                    < 0.05
                )[0]
            ],
        )
    # Exact bootstrap distribution at the disputed margin, conditional on these 96 worlds.
    assert (np.unique(w[ch], return_counts=True)[1] == 6).all()
    x = scores("request_context") - scores("no_belief")
    y = np.round(np.bincount(w[ch] % 96, weights=x[ch].mean(1)) * 8).astype(int)
    z0 = y.min()
    mass = np.bincount(y - z0) / 96
    prob = np.array([1.0])
    for _ in range(96):
        prob = np.convolve(prob, mass)
    axis = (np.arange(len(prob)) + 96 * z0) / (576 * 8)
    assert abs(prob.sum() - 1) < 1e-12
    out["exact_boot"] = dict(
        lower=float(axis[np.searchsorted(np.cumsum(prob), 0.05)]),
        adverse_weight=float(prob[axis <= -0.01].sum()),
        empirical_seeded_low=out["pairs"]["request_context-no_belief"]["change"]["low"],
    )
    match = z["b_tag"][::2] == "matched"
    out["recall"] = {}
    for a in [
        "request_context_recall",
        "request_context_recall_nokey",
        "request_context_recall_exchange",
        "no_belief_recall",
        "request_context_recall_force",
        "empty_reinstated",
        "request_context",
    ]:
        b = scores(a, "both", "b")
        out["recall"][a] = dict(
            accuracy=float(b[match].mean()),
            by_fit=(b[match].sum(0) * 4).tolist(),
            unique_pairs=int((b[match].sum(1) > 0).sum()),
        )
    out["ordinary"] = {}
    for a in ["request_context", "no_belief", "latest", "empty", "refine", "softmax_no_belief", "mean"]:
        error = scores(a, "allmse")
        i = np.flatnonzero(o)[np.argmax(error[o].mean(1))]
        out["ordinary"][a] = dict(
            mse=float(error[o].mean()),
            worst=[int(w[i]), int(z["p_t"][i]), float(error[i].mean())],
            truth=float(scores(a, "hits_all")[o].mean(1).sum() / z["p_den_all"][o].sum()),
        )
    for name in ["exact_boot", "recall", "ordinary"]:
        print(name, out[name])
    (ROOT / "audit.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
