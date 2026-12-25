from pathlib import Path
import json, sys, numpy as np
from scipy.special import softmax

A = Path(__file__).resolve().parent
sys.path.insert(0, str(A.parent / "20261220_layer_look"))
import judge as J

J.ROOT = A


def write(k, z):
    (A / (k + ".json")).write_text(json.dumps(z, indent=1, allow_nan=False) + "\n")


J.write = write


def main():
    d = {}
    for name, field in [
        ("direct", "active"),
        ("endpoint", "active"),
        ("late", "active"),
        ("direct", "wrong"),
        ("direct", "last"),
    ]:
        z = np.stack([np.load(A / f"run/frozen_{name}{s}.npz")[field] for s in (9217, 9218)]).astype(float)
        d[name if field == "active" else field] = softmax(z.sum(-1) / 0.125, axis=2)
    d["uniform"] = J.E.unif[None]
    d["published"] = J.E.q[None]
    metrics = {}
    pairs = [("direct", k) for k in d if k != "direct"] + [
        ("late", "endpoint"),
        ("endpoint", "uniform"),
        ("endpoint", "published"),
    ]
    for k in [
        "visual",
        "joint",
        "death",
        "changed",
        "continued",
        "reward",
        "visual_return",
        "pay",
        "expert",
        "zombie",
        "skeleton",
    ]:
        x, t = J.E.metrics[k]
        metrics[k] = ({n: (y * x[None]).sum(-1) for n, y in d.items()}, t)
    # Use the same whole-game paired estimator without assuming three fits.
    out = {a + "_vs_" + b: {} for a, b in pairs}
    raw = {"pairs": np.array(list(out)), "ep": J.E.ep}
    for k, (s, use) in metrics.items():
        a = np.stack([s[x] - s[y] for x, y in pairs])
        ids, index, n = np.unique(J.E.ep[use], return_inverse=True, return_counts=True)
        v = np.zeros((len(n), len(pairs)))
        rows = a.mean(1)[:, use].T
        raw[k] = rows.astype("f")
        raw[k + "_mask"] = use
        np.add.at(v, index, rows)
        rng = np.random.default_rng(352109)
        sims = []
        for _ in range(20):
            w = rng.multinomial(len(n), np.full(len(n), 1 / len(n)), 500).astype(float)
            sims.append((w @ v) / (w @ n)[:, None])
        alpha = 0.025 if k in ["visual", "joint"] else 0.05
        bounds = np.quantile(np.vstack(sims), [alpha / 2, 1 - alpha / 2], axis=0)
        for j, (x, y) in enumerate(pairs):
            out[x + "_vs_" + y][k] = dict(
                delta=[float(rows[:, j].mean()), *bounds[:, j].tolist()],
                seeds=a[j][:, use].mean(1).tolist(),
                n=int(use.sum()),
                games=len(n),
            )
    write("frozen_scores", out)
    np.savez_compressed(A / "frozen_scores.npz", **raw)
    for k, v in out.items():
        print(k, *[round(v[j]["delta"][0], 6) for j in ("visual", "joint", "death", "changed", "pay")])


if __name__ == "__main__":
    main()
