"""Aggregate only complete matched walks. Resample whole mazes, including all their cells together."""

from pathlib import Path
import json, numpy as np, sys

HOME = Path(__file__).parent
ROOT = HOME / "run" / "world"
TAGS = ("poor-bare", "poor-time", "poor-shared", "clean-bare", "clean-time")
FEATURES = ("code", "code_zero", "rgb", "rgb_zero", "reader")
ORDER = [(g, j) for j in range(24) for g in (2, 3, 4, 5)]


def cases():
    names = [(k, ROOT / f"frame-{k[0]}-{k[1]}-") for k in ORDER]
    rows = []
    source = set()
    for k, stem in names:
        files = [Path(str(stem) + t + ".npz") for t in TAGS]
        if any(not f.is_file() for f in files):
            continue

        def load(f):
            with np.load(f) as z:
                return {k: v for k, v in z.items()}

        hits = [load(f) for f in files]
        for d, tag in zip(hits, TAGS):
            source.add(str(d["source"]))
            assert (int(d["g"]), int(d["j"])) == k and d["arm"] == tag
            assert d["scores"].shape == (8, 81, 5)
            for a in ("kind", "t", "reward"):
                assert np.array_equal(d[a], hits[0][a])
            assert np.array_equal(d["scores"][..., 4], hits[0]["scores"][..., 4])
            assert int(d["uses"]) == (0 if tag.endswith("bare") else 109)
        rows.append({t: np.stack([d[t] for d in hits]) for t in hits[0] if t not in ("arm", "source")})
    if not rows:
        return {}
    assert len(source) == 1
    data = {k: np.stack([d[k] for d in rows]) for k in rows[0]}
    return data


def ratio(n, d, idx):
    samples = n[idx].sum(1) / np.maximum(1.0e-15, d[idx].sum(1))
    return [float(n.sum() / max(d.sum(), 1.0e-15)), *np.percentile(samples, [2.5, 97.5]).tolist()]


def measure(d, on):
    f = {k: v[on] for k, v in d.items()}
    n = len(f["t"])
    gen = np.random.default_rng(25884)
    idx = gen.integers(n, size=(6000, n))
    info = dict(mazes=n, frames=int(f["t"][:, 0].size), wins={}, scores={}, resources={})
    y = f["kind"][:, 0]

    def sum_one(e, valid):
        count = valid.reshape(n, -1).sum(-1)
        total = (e * valid[:, None]).reshape(n, len(TAGS), -1).sum(-1).astype("float64")
        if int(count.sum()) == 0:
            return None
        parts = {tag: ratio(total[:, i], count, idx) for i, tag in enumerate(TAGS)}
        out = dict(n=int(count.sum()), mean=parts)
        for k, i, j in [
            ("poor", 1, 0),
            ("shared", 2, 0),
            ("clean", 4, 3),
            ("cost", 0, 3),
            ("vs_shared", 1, 2),
        ]:
            out[k] = ratio(total[:, i] - total[:, j], total[:, j], idx)
        lost = total[:, 0] - total[:, 3]
        spent = total[:, 0] - total[:, 1]
        complete = lost[idx].sum(1)
        # Quoting a fraction recovered is misleading if even the denominator is ambiguous.
        if np.percentile(complete, 2.5) > 0:
            out["restored"] = [
                float(spent.sum() / lost.sum()),
                *np.percentile(spent[idx].sum(1) / complete, [2.5, 97.5]).tolist(),
            ]
        out["wins"] = int((total[:, 1] < total[:, 0]).sum())
        return out

    for name, valid in [("return", y == 4), ("recent", y == 2), ("unseen", y == 1), ("all", y >= 0)]:
        info["scores"][name] = {
            key: sum_one(f["scores"][..., k].astype("float64"), valid) for k, key in enumerate(FEATURES)
        }
    r = f["reward"][:, 0]
    for k in ("prior", "react"):
        info["scores"][k] = sum_one(f[k].astype("float64"), r >= 0)
        info["scores"][k + "_event"] = sum_one(f[k].astype("float64"), r > 0)
    info["resources"] = dict(
        max_mb=float(f["mb"].max()), mean_s=float(f["dt"].mean()), total_s=float(f["dt"].sum())
    )
    return info


def main(n=96):
    data = cases()
    if not data:
        print("No complete pairs")
        return
    real = len(data["g"])
    print("whole groups", real)
    if real < n:
        return
    large = (data["g"][:, 0] + data["j"][:, 0]) % 2 == 1
    stats = {
        k: measure(data, v)
        for k, v in [("all", large | ~large), ("small", ~large), ("large", large)]
        if v.any()
    }
    (HOME / "forecasts.json" if real == 96 else HOME / "run" / "interim.json").write_text(
        json.dumps(stats, indent=1, allow_nan=False) + "\n"
    )
    for a, b in [
        ("return", "code"),
        ("return", "code_zero"),
        ("return", "rgb"),
        ("return", "rgb_zero"),
        ("recent", "rgb"),
        ("unseen", "rgb"),
        ("prior", None),
    ]:
        v = stats["all"]["scores"][a]
        if b:
            v = v[b]
        if not v:
            continue
        print(
            a,
            b,
            v["n"],
            "vs base %",
            np.round(np.asarray(v["poor"]) * 100, 2),
            "vs global %",
            np.round(np.asarray(v["vs_shared"]) * 100, 2),
            "guard %",
            np.round(np.asarray(v["clean"]) * 100, 2),
        )


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 96)
