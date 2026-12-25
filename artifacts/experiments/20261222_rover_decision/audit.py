"""Independent counts and paired uncertainty from the archived trajectories."""

import numpy as np, json
from pathlib import Path


def load(k):
    return json.loads(Path(k + ".json").read_text())


def eq(x, y):
    np.testing.assert_allclose(x, y, atol=1.0e-9)


def check():
    report = {}
    for src in ("drive", "inset"):
        records = load(src)
        paths = np.load(src + ".npz")
        for mode, summary in records["summary"].items():
            visits = 0
            for seed, row in records["rows"].items():
                xyz = paths[seed + "_" + mode]
                hits = []
                for i, v in enumerate(([4.0, 0.0], [0.0, 0.0])):
                    start = 0 if i == 0 else hits[0] + 1
                    matches = np.flatnonzero(np.linalg.norm(xyz[start:, :2] - v, axis=-1) <= 0.55)
                    if not matches.size:
                        break
                    hits.append(int(start + matches[0]))
                assert hits == row[mode]["real"]
                eq(np.linalg.norm(xyz[-1, :2]), row[mode]["home_m"])
                visits += len(hits) == 2
            assert visits == summary["success"]
            report[src + "_" + mode] = int(visits)
    c = load("calibrate")
    for name, rows in c["rows"].items():
        for k in rows[0]:
            score = sum(len(r[k]["hit"]) == 2 for r in rows)
            assert score == c["summary"][name + "_" + k]["passed"]
            report[name + "_" + k] = score
    d = np.load("routes.npz")
    p = d["paths"]
    hit = (abs(p[..., 0]) >= 3.5) & (abs(p[..., 1]) <= 1.0)
    score = np.where(hit.any(-1), hit.argmax(-1), 61)
    np.testing.assert_array_equal(score, d["score"])
    # An assignment flip should be invisible at the start.
    eq(p[:, 0, :, :, 0], p[:, 1, :, :, 0])
    s = score[:, :, :, 0]
    b = np.arange(48)[:, None]
    reg = np.arange(2)[None, :]
    i = s.mean(1).argmin(1)[:, None]
    blind = s[b, reg, i]
    eq(blind.mean() / 10, load("routes")["best_fixed"]["penalized_s"])
    w = np.random.default_rng(123).multinomial(48, np.full(48, 1 / 48), 20000) / 48
    numbers = {}
    for j, k in enumerate(["distance", "encoder"]):
        idx = d["prev"][:, :, :, j].argmax(-1)
        own = s[b, reg, idx]
        swap = s[b, reg, 1 - idx]
        assert int((own > 60).sum()) == load("routes")[k]["miss"]
        eq(own.mean() / 10, load("routes")[k]["penalized_s"])
        for name, other in [("best_fixed", blind), ("swapped", swap)]:
            for measure, gap in [
                ("seconds", (other - own) / 10),
                ("success", (other > 60) * 1.0 - (own > 60)),
            ]:
                diff = gap.mean(1)
                numbers[k + "_" + name + "_" + measure] = [
                    diff.mean(),
                    *np.quantile(w @ diff, [0.025, 0.975]),
                ]
    report["routes"] = numbers
    f = np.load("live.npz")["cases"]
    u = np.load("traction.npz")
    eq(f[:180, 4], u["obs"])
    eq(f[:180, 5:10], u["tracks"][:, :5, :2])
    eq(f[:180, 10:], u["tracks"][:, 5:][:, :, [2, 4]])
    assert len(f) == 468
    geom = np.load("geometry.npz")["rows"]
    for h in [1, 5, 15]:
        t = geom[geom[:, 2] == h]
        n = t[:, 5].sum()
        rg = load("geometry")[str(h) + "_all"]
        assert rg["points"] == n
        for k, col in [("best_translation", 6), ("ground", 9), ("bins16", 11)]:
            eq(t[:, col].sum() / n, rg[k])
    grouped = load("craftax")["scores"]
    for k in ["mean", "reference"]:
        eq(
            sum(r[k] * r["n"] for key, r in grouped.items() if key.startswith("gap_")),
            grouped["archive"][k] * grouped["archive"]["n"],
        )
    print(report)
    Path("audit.json").write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    check()
