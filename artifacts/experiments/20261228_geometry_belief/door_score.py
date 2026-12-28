"""Independent count and matched response analysis of the barrier interventions."""

from pathlib import Path
import numpy as np, json, sys, hashlib
from collections import Counter

ROOT = Path(__file__).resolve().parent
RUN = ROOT / "run" / "opening"
ORD = ("whole", "archive", "belief_record", "belief", "denied", "record", "control")


def available():
    census = json.loads((ROOT / "opening_census.json").read_text())
    meta = {}
    for item, v in census.items():
        if v["g"] == 10:
            continue
        path = RUN / f"door-{item}.npz"
        if not path.exists():
            continue
        with np.load(path) as f:
            changes = f["change"]
            record = json.loads(str(f["metadata"]))
            assert json.loads(str(f["item"])) == v
        nonzero = np.flatnonzero((changes[:, 0] + changes[:, 2]) > 0)
        options = []
        for b, t in zip(nonzero[:-1], nonzero[1:]):
            if t - b < 66:
                continue
            ray, other = changes[t, 4:]
            old = changes[:t, :]
            if (
                ray >= 12
                and ray >= other
                and old[:, 4].max() >= 49
                and old[:, 4].sum() >= 0.8 * old[:, 1].sum()
            ):
                options.append((int(ray), -int(t), int(t - b - 1)))
        q = max(options) if options else None
        meta[item] = dict(
            seed=record["seed"],
            size=v["size"],
            before=v["before"],
            steps=record["valid"],
            requested=v["until"] + 1,
            matched_camera=record["max_position"],
            whole_record=record["valid"] == v["until"] + 1,
            strict_gaps=len(record["gap"]),
            candidate=q is not None,
            at=None if q is None else -q[1],
            gap=None if q is None else q[2],
        )
    return meta


def compare(pred, true, mask):
    count = len(true)
    # Trial, mechanism, branch, location, channels. Difference of the two means.
    real = true[:, 1] - true[:, 0]
    mean = pred.mean(1)
    a = mean[:, :, 0]
    b = mean[:, :, 1]
    w = mask[:, None, :, None]
    pair = lambda x, y: (x * y * w).sum((2, 3))
    mass = pair(real[:, None], real[:, None])
    agreement = pair(b - a, real[:, None])
    move = pair(b - a, b - a)
    x, y = true[:, None, 0], true[:, None, 1]
    gooda = pair(a - x, a - x)
    goodb = pair(b - y, b - y)
    bada = pair(a - y, a - y)
    badb = pair(b - x, b - x)
    paired = 0.5 * (bada + badb - gooda - goodb)
    assert np.allclose(agreement, paired, atol=1.0e-9)
    assert (agreement[:, -1] == 0).all() and (move[:, -1] == 0).all()
    use = mass[:, 0] > 1.0e-12
    if not use.any():
        return {}
    mass = mass[:, 0][use]
    keys = np.where(use)[0]
    bag = np.random.default_rng(13806).integers(len(mass), size=(8000, len(mass)))

    def ratio(x, y=None):
        if y is None:
            y = np.ones_like(x)
        return [float(x.sum() / y.sum()), *np.percentile(x[bag].sum(1) / y[bag].sum(1), [2.5, 97.5]).tolist()]

    data = dict(
        n=int(use.sum()),
        cells=int(mask[use].sum()),
        target_mass=float(mass.sum()),
        max_share=float(mass.max() / mass.sum()),
    )
    for i, arm in enumerate(ORD):
        hits = agreement[use, i]
        match = (hits > 0).astype(float) + 0.5 * (hits == 0)
        both = (gooda[use, i] < bada[use, i]) & (goodb[use, i] < badb[use, i])
        val = ratio(hits, mass)
        coef = hits / mass
        if len(mass) > 1:
            jack = (hits.sum() - hits) / (mass.sum() - mass)
        else:
            jack = coef
        seed = [
            float((((p[:, i, 1] - p[:, i, 0]) * real * mask[:, :, None])[keys]).sum() / mass.sum())
            for p in pred.transpose(1, 0, 2, 3, 4, 5)
        ]
        data[arm] = dict(
            response=val,
            seed=seed,
            scale=float(np.sqrt(move[use, i].sum() / mass.sum())),
            median=float(np.median(coef)),
            proportion=ratio(match),
            strict_pair=ratio(both.astype(float)),
            matched_error=float(
                (gooda[use, i] + goodb[use, i]).sum() / (2 * mask[use].sum() * real.shape[-1])
            ),
            jack=[float(jack.min()), float(jack.max())],
        )
    data["whole_vs_no_spatial"] = ratio((agreement[:, 0] - agreement[:, 2])[use], mass)
    data["belief_minus_no_recall"] = ratio((agreement[:, 3] - agreement[:, 4])[use], mass)
    return data


def report(mode):
    meta = available()
    tags = [k for k, v in meta.items() if v["candidate"]]
    print(
        "eligible",
        len(tags),
        "/",
        len(meta),
        Counter([r["size"] for r in meta.values() if r["candidate"]]),
        flush=True,
    )
    if mode == "census":
        if len(meta) == 96:
            (ROOT / "door_inventory.json").write_text(json.dumps(meta, indent=1) + "\n")
        return
    if mode == "trial":
        tags = ["10-8"]
    else:
        assert len(meta) == 96
    facts = []
    ceiling = []
    for k in tags:
        with np.load(RUN / "read" / f"door-{k}.npz") as f:
            row = dict(f)
        assert str(row["item"]) == k and tuple(row["sites"]) == ORD and row["pred"].shape[:4] == (4, 7, 2, 81)
        assert np.array_equal(row["pred"][:, 6, 0], row["pred"][:, 6, 1])
        st = json.loads(str(row["stats"]))
        assert st["gap"] >= 65
        if mode != "trial":
            assert st["gap"] == meta[k]["gap"] and st["t"] == meta[k]["at"]
        ceiling.append(str(row["source"]))
        facts.append(row)
    assert len(set(ceiling)) == 1
    src = json.loads(ceiling[0])
    assert src["source"] == hashlib.sha256((ROOT / "door_belief.py").read_bytes()).hexdigest()
    assert src["scene"] == hashlib.sha256((ROOT / "door_render.py").read_bytes()).hexdigest()
    assert src["model"] == json.loads((ROOT / "run" / "matrix5" / "source.json").read_text())["model"]
    stack = lambda name: np.stack([f[name] for f in facts])
    pred = stack("pred").astype(float)
    target = stack("goal").astype(float)
    mask = stack("mask")
    stats = [json.loads(str(z["stats"])) for z in facts]
    changes = [json.loads(str(z["changes"])) for z in facts]
    out = dict(
        scenes=tags,
        n=len(tags),
        enough=len(tags) >= 12,
        maximum_prior_pose_mismatch=float(stack("camera_match").max()),
        history_shift={k: float(np.median([z[k] for z in changes])) for k in changes[0]},
        details={k: np.percentile([s[k] for s in stats], [0, 25, 50, 75, 100]).tolist() for k in stats[0]},
    )
    for key, use in [("changed", mask), ("outside", ~mask), ("all", np.ones_like(mask))]:
        data = out[key] = compare(pred, target, use)
        if not data:
            continue
        print(key, data["n"], "cells", data["cells"], "weight", round(data["max_share"], 3))
        for name in ORD:
            print(
                name,
                np.round(data[name]["response"], 4),
                "agree",
                round(data[name]["proportion"][0], 3),
                "both",
                round(data[name]["strict_pair"][0], 3),
            )
    if mode == "report":
        (ROOT / "door_results.json").write_text(json.dumps(out, indent=1, allow_nan=False) + "\n")


if __name__ == "__main__":
    assert sys.argv[1] in ("census", "report", "trial")
    report(sys.argv[1])
