"""Independent whole-walk reduction. Every file is an actual real-time causal stream."""

import sys, json, hashlib
from pathlib import Path
import numpy as np
from world_metrics import estimate

BASE = Path(__file__).parent
HOME = BASE / "run" / "terminal"
VIEWS = ("poor", "good", "clean")
LABELS = ("file", "off", "move", "trust", "both")
COMP = dict(
    both_off=(4, 1),
    both_file=(4, 0),
    both_trust=(4, 3),
    both_shift=(4, 2),
    trust_off=(3, 1),
    move_off=(2, 1),
    move_file=(2, 0),
    file_off=(0, 1),
)


def measure(e, mask):
    sums = (e * mask[:, :, None, :]).sum((1, 3))
    n = mask.sum((1, 2))
    random = np.random.default_rng(1049).integers(0, len(e), size=(8000, len(e)))
    result = dict(
        cells=int(n.sum()),
        walks=int((n > 0).sum()),
        mean={k: estimate(sums[:, i], n, random) for i, k in enumerate(LABELS)},
    )
    for name, (a, b) in COMP.items():
        x = sums[:, a]
        y = sums[:, b]
        jack = (x.sum() - x) / (y.sum() - y) - 1
        result[name] = dict(
            rate=estimate(x - y, y, random),
            wins=int((x < y).sum()),
            median=float(np.median(x / y - 1)),
            influence=[float(jack.min()), float(jack.max())],
        )
    return result


def run():
    panel = {}
    for g in range(2, 6):
        for j in (1, 5, 9, 13, 18, 22):
            row = panel[g, j] = {}
            for view in VIEWS:
                with np.load(HOME / f"{g}-{j}-{view}.npz") as f:
                    row[view] = dict(f)
    headers = set()
    masks = []
    for (g, j), data in panel.items():
        clear = data["clean"]
        with np.load(BASE / "run" / "world" / f"frame-{g}-{j}-clean-bare.npz") as original:
            assert np.array_equal(clear["kind"], original["kind"]) and np.array_equal(
                clear["times"], original["t"]
            )
        for name, q in data.items():
            headers.add(str(q["provenance"]))
            assert (
                int(q["g"]) == g and int(q["j"]) == j and q["mode"] == name and tuple(q["labels"]) == LABELS
            )
            assert np.array_equal(q["times"], clear["times"]) and np.array_equal(q["kind"], clear["kind"])
            assert q["errors"].shape == (8, 5, 81) and np.isfinite(q["errors"]).all()
            assert q["fix"].shape == (1 + q["times"].max(), 2) and np.all((q["fix"] >= 1) & (q["fix"] <= 7))
        masks.append(clear["kind"])
    assert len(headers) == 1
    source = json.loads(next(iter(headers)))
    assert (
        source["frames"] == 25600000
        and source["special"] == hashlib.sha256((BASE / "terminal.py").read_bytes()).hexdigest()
    )
    labels = np.stack(masks)
    sizes = np.array([(g + j) % 2 for g, j in panel])
    result = dict(provenance=source, walks=len(panel))
    for name in VIEWS:
        look = np.concatenate([v[name]["fix"] for v in panel.values()])
        varied = np.concatenate([v[name]["variation"] for v in panel.values()])
        ref = np.concatenate([v["clean"]["fix"] for v in panel.values()])
        counts = np.zeros((7, 7), int)
        np.add.at(counts, tuple((look - 1).T), 1)
        z = result[name] = dict(
            steps=len(look),
            gaze_vs_uniform=float(varied.mean()),
            gaze_vs_clean=float((look != ref).any(1).mean()),
            use=counts.tolist(),
        )
        q = np.stack([r[name]["errors"] for r in panel.values()]).astype(float)
        for label, test in (("all", sizes >= 0), ("small", sizes == 0), ("large", sizes == 1)):
            y = z[label] = {}
            for region, mask in (("return", labels == 4), ("recent", labels == 2), ("all", labels >= 0)):
                y[region] = measure(q[test], mask[test])
        print(name, len(look), round(z["gaze_vs_uniform"], 4))
        for region in ("return", "all"):
            row = z["all"][region]
            print(region, row["cells"], *(f"{k} {np.round(np.array(row[k]['rate']) * 100, 2)}" for k in COMP))
    (BASE / "terminal_results.json").write_text(json.dumps(result, indent=1, allow_nan=False) + "\n")


if __name__ == "__main__":
    run()
