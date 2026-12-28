"""Score the terminal confirmation by resampling complete worlds. Never select by a forecast."""

from pathlib import Path
import numpy as np, json, sys, hashlib

HOME = Path(__file__).resolve().parent
ROOT = HOME / "run" / "confirm"
PANEL = Path.home() / ".cache" / "saccade_runs" / "20261223_maze_judge" / "panel" / "dev.npz"
VIEWS = ("poor", "good", "clean")
ARMS = ("file", "off", "move", "trust", "both", "center", "linked")
PAIRS = dict(
    link_time=(6, 4),
    link_trust=(6, 3),
    link_off=(6, 1),
    link_file=(6, 0),
    link_center=(6, 5),
    center_time=(5, 4),
    center_trust=(5, 3),
    center_off=(5, 1),
    both_off=(4, 1),
    both_file=(4, 0),
    both_trust=(4, 3),
    trust_off=(3, 1),
    move_off=(2, 1),
    both_move=(4, 2),
    file_off=(0, 1),
)
N = 100000


def raw():
    check = json.loads((HOME / "confirmation_check.json").read_text())
    sig = check["signature"]
    assert sig["program"] == hashlib.sha256((HOME / "confirmation.py").read_bytes()).hexdigest()
    assert sig["rela"] == hashlib.sha256((HOME / "relative.py").read_bytes()).hexdigest()
    assert sig["source"] == json.loads((HOME / "terminal_results.json").read_text())["provenance"]
    with np.load(PANEL) as f:
        maze, worlds, time, labels = [f[k] for k in ("mazes", "cell_maze", "cell_t", "cell_label")]
    data = []
    verdict = []
    rosters = []
    address = []
    fix = []
    for index, (g, j) in enumerate(maze):
        if j in (1, 5, 9, 13, 18, 22):
            continue
        active = worlds == index
        qty = labels[active].reshape(-1, 81)
        where = time[active].reshape(-1, 81)
        ranked = sorted(sorted(range(len(qty)), key=lambda x: -int(np.count_nonzero(qty[x] == 4)))[:8])
        verdict.append(qty[ranked])
        rosters.append((int(g), int(j)))
        address.append(int((g + j) % 2))
        group = []
        seen = []
        for sensor in VIEWS:
            with np.load(ROOT / f"{g}-{j}-{sensor}.npz") as z:
                assert tuple(z["labels"]) == ARMS and str(z["mode"]) == sensor
                assert sig == json.loads(str(z["header"])) and (int(z["g"]), int(z["j"])) == (g, j)
                assert np.array_equal(z["times"], where[ranked, 0]) and np.array_equal(z["kind"], qty[ranked])
                assert (
                    z["errors"].shape == (8, 7, 81)
                    and np.isfinite(z["errors"]).all()
                    and (z["errors"] >= 0).all()
                )
                assert z["fix"].shape == (int(z["times"].max()) + 1, 2) and np.all(
                    (z["fix"] >= 1) & (z["fix"] <= 7)
                )
                group.append(z["errors"].astype(float))
                seen.append(z["fix"])
        fix.append(np.stack(seen))
        data.append(np.stack(group))
    assert len(rosters) == len(set(rosters)) == 72
    eyes = np.concatenate(fix, axis=1)
    return (
        np.stack(data),
        np.stack(verdict),
        np.array(address),
        dict(walks=rosters, steps=int(eyes.shape[1]), different=(eyes != eyes[2:]).any(-1).sum(1).tolist()),
    )


def sample(errors, region, rep, light):
    n = len(errors)
    counts = region.sum((1, 2))
    total = (errors * region[:, None, :, None, :]).sum((2, 4))
    bag = rep @ total.reshape(n, -1)
    bag = bag.reshape(len(rep), 3, len(ARMS))
    assert (counts > 0).all() and (bag > 0).all()
    means = total.sum(0) / counts.sum()
    result = {"walks": n, "cells": int(counts.sum())}
    for i, view in enumerate(VIEWS):
        report = result[view] = dict(error={arm: float(means[i, j]) for j, arm in enumerate(ARMS)})
        for name, (x, y) in PAIRS.items():
            a = total[:, i, x]
            b = total[:, i, y]
            rate = float(a.sum() / b.sum() - 1)
            ratio = bag[:, i, x] / bag[:, i, y] - 1
            jack = (a.sum() - a) / (b.sum() - b) - 1
            report[name] = dict(
                relative=[rate, *np.percentile(ratio, [2.5, 97.5]).tolist()],
                wins=int(np.sum(a < b)),
                median=float(np.median(a / b - 1)),
                equal=float((a / counts).mean() / (b / counts).mean() - 1),
                jack=[float(jack.min()), float(jack.max())],
            )
    interactions = {}
    for name in ("both_trust", "link_trust", "both_off", "link_off"):
        i, j = PAIRS[name]
        by = bag[:, 0, i] / bag[:, 0, j] - bag[:, 1, i] / bag[:, 1, j]
        observed = means[0, i] / means[0, j] - means[1, i] / means[1, j]
        interactions[name] = [float(observed), *np.percentile(by, [2.5, 97.5]).tolist()]
    result["extra_gain_with_better_sensor"] = interactions
    return result


def score():
    data, regions, size, check = raw()
    out = dict(check=check, bootstrap=N)
    for label, yes in [("all", size >= 0), ("small", size == 0), ("large", size == 1)]:
        recipe = out[label] = {}
        n = int(yes.sum())
        rep = np.random.default_rng(56813).multinomial(n, np.full(n, 1.0 / n), size=N).astype(float)
        for title, mask in [("recent", regions == 2), ("return", regions == 4), ("all", regions >= 0)]:
            report = recipe[title] = sample(data[yes], mask[yes], rep, label != "all")
            if label == "all":
                for k in VIEWS:
                    print(
                        title,
                        k,
                        report["cells"],
                        *[
                            name + " " + str(np.round(np.array(report[k][name]["relative"]) * 100, 3))
                            for name in ("link_time", "link_trust", "link_off", "both_off", "both_trust")
                        ],
                        flush=True,
                    )
    out["passes"] = (
        out["all"]["recent"]["poor"]["link_time"]["relative"][2] < 0.0
        and out["all"]["return"]["poor"]["link_time"]["relative"][2] <= 0.02
    )
    print("primary", out["passes"])
    (HOME / "confirmation_results.json").write_text(json.dumps(out, indent=1, allow_nan=False) + "\n")


def precision():
    # Resampling precision of the original rule on 24 walks. Retain the first result.
    from relative_score import samples, evaluate

    x, k, _ = samples("poor")
    values = (x * (k == 2)[:, :, None, :]).sum((1, 3))
    rng = np.random.default_rng(32716)
    v = values[:, [6, 4]]
    q = []
    for _ in range(10):
        z = rng.multinomial(24, np.full(24, 1 / 24), size=N) @ v
        q.append(z[:, 0] / z[:, 1] - 1)
    whole = np.concatenate(q)
    original = evaluate(x, k == 2)["link_vs_time"]
    p = float(np.mean(whole >= 0.0))
    doc = dict(
        original=original,
        N=len(whole),
        independent=np.percentile(whole, [2.5, 97.5]).tolist(),
        prob_not_improved=p,
        mc_standard_error_for_tail=float(np.sqrt(p * (1.0 - p) / len(whole))),
        windows_of_8000=np.percentile(whole.reshape(-1, 8000), 97.5, 1).tolist(),
    )
    print(original, "MC", doc["independent"], p)
    (HOME / "precision_check.json").write_text(json.dumps(doc, indent=1) + "\n")


if __name__ == "__main__":
    if sys.argv[1:] == ["sensitivity"]:
        precision()
    else:
        score()
