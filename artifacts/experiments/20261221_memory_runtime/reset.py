"""Audit simulator hints and attempt registration using first-view AP1 sensor evidence only."""

import numpy as np, json, sys
from pathlib import Path
from collections import Counter
from scipy.special import softmax

root = Path(__file__).resolve().parent
p = root.parent
ph = p / "20261221_phase5"
sys.path.insert(0, str(p / "20261218_phase2"))
from layout import SLOT, OFF

loc = Path.home() / ".cache/saccade_runs"
panels = [
    ("older_train", loc / "20261218_request_context/data", range(9)),
    ("phase2_judge", loc / "20261218_request_context/data", range(9, 13)),
    ("correlated", loc / "20261220_law_demand/data", range(28, 41)),
    ("train", ph / "run/data", range(28, 37)),
    ("forecast", ph / "run/data", range(4)),
    ("ind0", ph / "run/independent0", range(4)),
    ("ind1", ph / "run/independent1", range(4)),
]


def matches():
    d = OFF[:, None] - OFF[None]
    # d is the translation needed to put a new camera on the old one.
    moves, indices = np.unique(d.reshape(-1, 2), axis=0, return_inverse=True)
    vocab = np.arange(len(moves))
    count = np.bincount(indices)
    valid = vocab[count >= len(OFF) / 3]
    pairs = [np.stack(np.where(indices.reshape(d.shape[:2]) == i), 1) for i in valid]
    return moves[valid], pairs


MOVES, PAIRS = matches()


def unit(x):
    return x / np.maximum(1.0e-7, np.linalg.norm(x, axis=-1, keepdims=True))


def register(sensors, reference):
    # Only first observed frame and a previous sensor reference. No oracle flag or coordinates.
    p = unit(sensors - sensors.mean(1, keepdims=True))
    gram = p[reference] @ p.transpose(0, 2, 1)
    a = np.stack([gram[:, i[:, 0], i[:, 1]].mean(-1) for i in PAIRS], 1)
    k = a.argmax(1)
    rank = np.partition(a, -2, axis=1)[:, -2:]
    return MOVES[k], rank[:, 1], rank[:, 1] - rank[:, 0]


def census():
    report = {}
    saved = {}
    for name, path, groups in panels:
        rows = []
        for g in groups:
            data = dict(np.load(path / f"meta{g}.npz"))
            a = np.load(path / f"{g}_p.npy", mmap_mode="r")
            for j in range(24):
                n = data["length"][j]
                get = lambda k: data[k][j, :n]
                start = np.flatnonzero(get("first"))
                length = np.diff(np.r_[start, n])
                if len(start) < 2:
                    continue
                frame = a[j, start][:, SLOT].astype("f")
                pred, score, gap = register(frame, 0)
                earlier, score2, gap2 = register(frame, np.maximum(0, np.arange(len(start)) - 1))
                truth = get("pos")[start].astype(int) - get("pos")[0]
                anchor = get("anchor")[start]
                assert np.array_equal(anchor, (truth == 0).all(1))
                assert np.array_equal(get("anchor"), np.repeat(anchor, length))
                rel = get("delta").astype(int).cumsum(0)
                assert np.array_equal(rel - np.repeat(rel[start], length, axis=0), get("position"))
                for i in range(1, len(start)):
                    rows.append(
                        dict(
                            world=24 * g + j,
                            t=start[i],
                            life=i + 1,
                            length=length[i],
                            early=max(0, min(768 - start[i], length[i])),
                            truth=truth[i],
                            pred=pred[i],
                            last=earlier[i],
                            score=score[i],
                            margin=gap[i],
                            recent=score2[i],
                            separation=gap2[i],
                        )
                    )
        c = {k: np.array([r[k] for r in rows]) for k in rows[0]}
        saved.update({name + "_" + k: v for k, v in c.items()})
        changed = (c["truth"] != 0).any(1)
        wrong = (c["pred"] != c["truth"]).any(1)
        out = dict(
            respawns=len(rows),
            shifted=int(changed.sum()),
            episodes_with_shift=len(set(c["world"][changed])),
            frames_later=int(c["length"].sum()),
            misplaced=int(c["length"][changed].sum()),
            prefix_later=int(c["early"].sum()),
            prefix_offset=int(c["early"][changed].sum()),
            prefix_restarts=int((c["early"] > 0).sum()),
            prefix_shifts=int(((c["early"] > 0) & changed).sum()),
            offsets=Counter(str(tuple(map(int, d))) for d in c["truth"][changed]),
            wrong_visual=int(wrong.sum()),
            shift_misses=int((wrong & changed).sum()),
            false_alarm=int((wrong & ~changed).sum()),
            frames_at_risk=int(c["length"][wrong].sum()),
        )
        for threshold in (0, 0.05, 0.10, 0.15, 0.20, 0.25):
            sel = c["margin"] >= threshold
            out[str(threshold)] = dict(
                attempts=int(sel.sum()),
                wrong=int((sel & wrong).sum()),
                correct_shift=int((sel & ~wrong & changed).sum()),
                false_shifts=int((sel & wrong & ~changed).sum()),
            )
        report[name] = out
        print(
            name,
            out["respawns"],
            out["shifted"],
            out["prefix_shifts"],
            out["wrong_visual"],
            out["false_alarm"],
            out["0.1"],
            flush=True,
        )
    # fraction of test selection directly affected, and indirect historical exclusions
    c = np.load(ph / "cases.npz")
    counts = {}
    for tag in np.unique(c["kind"]):
        counts[tag] = Counter()
    for g in range(9, 13):
        data = dict(np.load(loc / "20261218_request_context/data" / f"meta{g}.npz"))
        for i in np.flatnonzero(c["world"] // 24 == g):
            j, t = c["world"][i] % 24, c["t"][i]
            z = counts[c["kind"][i]]
            z.update(
                dict(
                    total=1,
                    unanchored=int(not data["anchor"][j, t]),
                    has_excluded=int((~data["anchor"][j, :t] & data["valid"][j, :t]).any()),
                )
            )
    report["selection"] = counts
    np.savez_compressed(root / "origin_events.npz", **saved)
    (root / "origin_counts.json").write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    census()
