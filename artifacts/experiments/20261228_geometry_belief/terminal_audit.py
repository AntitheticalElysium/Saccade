"""Check final checkpoint and all paired decisions from raw per-event files.
Resample the same walks across the two odometry corruptions before comparing their effects.
"""

from pathlib import Path
import json, numpy as np, sys, hashlib
from audit import digest, ROOT, RUN, DEV, REPO

SETTINGS = ("poor", "good", "clean")


def run(include):
    normal = json.loads((ROOT / "terminal_results.json").read_text())
    late = json.loads((ROOT / "relative_results.json").read_text()) if include else None
    source = normal["provenance"]
    assert digest(REPO / "artifacts/saccade_ap16_maze/p1_world1/ckpt_10.pt") == source["state"]
    assert source["mixture"] == 1.0 and source["eye"] == 6021
    assert source["loader"] == digest(ROOT / "terminal_final.py") and source["special"] == digest(
        ROOT / "terminal.py"
    )
    assert source["observer"] == digest(ROOT.parent / "20261228_aw16_motor" / "live.py")
    with np.load(DEV) as f:
        panel = {k: f[k] for k in ("mazes", "cell_maze", "cell_label", "cell_t")}
    walks = []
    region = []
    count = []
    fix = []
    for i, (g, j) in enumerate(panel["mazes"]):
        if j not in [1, 5, 9, 13, 18, 22]:
            continue
        pick = panel["cell_maze"] == i
        target = panel["cell_label"][pick].reshape(-1, 81)
        events = panel["cell_t"][pick].reshape(-1, 81)
        idx = sorted(sorted(range(len(target)), key=lambda z: -int((target[z] == 4).sum()))[:8])
        region.append(target[idx])
        ep = []
        eyes = []
        for condition in SETTINGS:
            name = f"{g}-{j}-{condition}.npz"
            with np.load(RUN / "terminal" / name) as r:
                assert np.array_equal(target[idx], r["kind"]) and np.array_equal(events[idx, 0], r["times"])
                assert json.loads(str(r["provenance"])) == source
                assert np.all(r["errors"] >= 0.0)
                values = r["errors"].astype(float)
                eyes.append(r["fix"])
                if include:
                    with np.load(RUN / "relative" / name) as z:
                        assert np.array_equal(r["errors"][:, 3:], z["errors"][:, :2])
                        assert np.array_equal(r["fix"], z["fix"]) and np.array_equal(r["kind"], z["kind"])
                        values = np.concatenate([values, z["errors"][:, 2:]], axis=1)
                ep.append(values)
        walks.append(np.stack(ep))
        fix.append((np.stack(eyes) != eyes[-1]).any(-1).sum(1))
        count.append(len(eyes[-1]))
    ready = np.stack(walks)
    area = np.stack(region)
    assert len(walks) == 24
    results = dict(
        checkpoint=source["state"],
        steps=sum(count),
        with_followup=include,
        fixation_changes_vs_clean=np.sum(fix, axis=0).tolist(),
    )
    bags = np.random.default_rng(619).integers(24, size=(10000, 24))
    for desc, m in [("return", area == 4), ("recent", area == 2), ("all", area >= 0)]:
        z = results[desc] = dict(questions=int(m.sum()))
        # Different implementation of the reduction: each shot is summed directly over its selected cells.
        totals = np.stack([a[:, mask].sum(1) for a, mask in zip(ready.transpose(0, 1, 2, 4, 3), m)])
        counts = m.sum((1, 2))
        for k, (x, y) in enumerate(
            [(4, 1), (4, 3), (4, 0)] + ([(6, 4), (6, 3), (6, 1), (5, 4)] if include else [])
        ):
            name = [
                "both_off",
                "both_trust",
                "both_file",
                "link_vs_time",
                "link_vs_weight",
                "link_vs_off",
                "centered_vs_time",
            ][k]
            a, b = totals[:, :, x], totals[:, :, y]
            improvement = 1.0 - a.sum(0) / b.sum(0)
            rep = 1.0 - a[bags].sum(1) / b[bags].sum(1)
            difference = rep[:, 1] - rep[:, 0]
            row = z[name] = dict(
                percent_gain=(improvement * 100).tolist(),
                better_minus_poor_pp=[
                    float(100 * (improvement[1] - improvement[0])),
                    *np.percentile(100 * difference, [2.5, 97.5]).tolist(),
                ],
                wins=(a < b).sum(0).tolist(),
                equal_maze_gain=(
                    100 * (1 - (a / counts[:, None]).sum(0) / (b / counts[:, None]).sum(0))
                ).tolist(),
            )
            for i, grade in enumerate(SETTINGS):
                table = (normal[grade]["all"] if k < 3 else late[grade])[desc]
                assert abs(table[name]["rate"][0] + improvement[i]) < 1.0e-8
                assert table[name]["wins"] == row["wins"][i]
            if desc == "return":
                print(
                    name,
                    np.round(row["percent_gain"], 3),
                    row["wins"],
                    np.round(row["better_minus_poor_pp"], 3),
                )
    print("checked", results["steps"], results["fixation_changes_vs_clean"])
    if include:
        (ROOT / "terminal_audit.json").write_text(json.dumps(results, indent=1, allow_nan=False) + "\n")


if __name__ == "__main__":
    run("all" in sys.argv[1:])
