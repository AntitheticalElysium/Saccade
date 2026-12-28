"""Check reproduction and adjudicate the prespecified between-date contrast on the matched last world."""

import numpy as np, json, hashlib
from pathlib import Path
from world_metrics import estimate

BASE = Path(__file__).resolve().parent
NEW = BASE / "run" / "relative"
ORD = BASE / "run" / "terminal"
names = ["file", "off", "move", "trust", "both", "center", "linked"]
pairs = dict(
    link_vs_time=(6, 4),
    link_vs_weight=(6, 3),
    link_vs_off=(6, 1),
    link_vs_file=(6, 0),
    centered_vs_time=(5, 4),
    centered_vs_weight=(5, 3),
    centered_vs_linked=(5, 6),
)


def samples(mode):
    examples = []
    labels = []
    sources = set()
    steps = []
    for g in range(2, 6):
        for j in (1, 5, 9, 13, 18, 22):
            f = f"{g}-{j}-{mode}.npz"
            with np.load(NEW / f) as first, np.load(ORD / f) as previous:
                sources.add(str(first["header"]))
                assert json.loads(str(first["header"]))["source"] == json.loads(str(previous["provenance"]))
                assert tuple(first["labels"]) == tuple(names[3:]) and tuple(previous["labels"]) == tuple(
                    names[:5]
                )
                for row in (first, previous):
                    assert int(row["g"]) == g and int(row["j"]) == j and str(row["mode"]) == mode
                for key in ("times", "variation", "fix", "kind"):
                    assert np.array_equal(first[key], previous[key])
                assert np.array_equal(previous["errors"][:, 3:5], first["errors"][:, :2])
                steps.append(len(first["fix"]))
                examples.append(np.concatenate([previous["errors"], first["errors"][:, 2:]], axis=1))
                labels.append(first["kind"])
    assert (
        len(sources) == 1
        and json.loads(next(iter(sources)))["code"]
        == hashlib.sha256((BASE / "relative.py").read_bytes()).hexdigest()
    )
    return np.stack(examples).astype(float), np.stack(labels), sum(steps)


def evaluate(data, mask):
    n = len(data)
    draws = np.random.default_rng(1049).integers(0, n, size=(8000, n))
    sums = (data * mask[:, :, None, :]).sum((1, 3))
    count = mask.sum((1, 2))
    out = dict(
        n=int(count.sum()),
        walks=int((count > 0).sum()),
        mean={k: estimate(sums[:, i], count, draws) for i, k in enumerate(names)},
    )
    for tag, (a, b) in pairs.items():
        x = sums[:, a]
        y = sums[:, b]
        jack = (x.sum() - x) / (y.sum() - y) - 1
        out[tag] = dict(
            rate=estimate(x - y, y, draws),
            median=float(np.median(x / y - 1)),
            wins=int((x < y).sum()),
            influence=[float(jack.min()), float(jack.max())],
        )
    return out


def table():
    out = {}
    prior = json.loads((BASE / "terminal_results.json").read_text())
    for mode in ("poor", "good", "clean"):
        data, kind, steps = samples(mode)
        d = out[mode] = dict(steps=steps)
        for label, mask in [("recent", kind == 2), ("return", kind == 4), ("all", kind >= 0)]:
            panel = d[label] = evaluate(data, mask)
            for k in names[:5]:
                assert np.allclose(panel["mean"][k], prior[mode]["all"][label]["mean"][k])
            print(
                mode,
                label,
                panel["n"],
                *(f"{k} {np.round(np.array(panel[k]['rate']) * 100, 2)}" for k in pairs),
            )
    trial = out["poor"]
    out["criterion"] = (
        trial["recent"]["link_vs_time"]["rate"][2] < 0.0
        and trial["return"]["link_vs_time"]["rate"][2] <= 0.02
    )
    print("primary", out["criterion"])
    (BASE / "relative_results.json").write_text(json.dumps(out, indent=1, allow_nan=False) + "\n")


if __name__ == "__main__":
    table()
