"""Report exact held first-turn direction and displacement without running the world."""

import argparse
import json
from pathlib import Path
from zipfile import BadZipFile

import numpy as np


HERE = Path(__file__).resolve().parent
RUN = HERE.parent / "20261205_pacman_canonical" / "run"
ARCHIVE = HERE.parent / "20261204_pacman_corpus_v2" / "run" / "positions_v2.npz"


def xy_delta(x, y):
    d = np.asarray(x - y, dtype=float)
    d[..., 0] = (d[..., 0] + 112) % 224 - 112
    return d


def norm(dx):
    return np.linalg.norm(dx, axis=-1)


def cosine(a, b):
    return (a * b).sum(-1) / np.maximum(norm(a) * norm(b), 1e-9)


def classify(step, old, new):
    result = np.full(len(step), "other", dtype="<U9")
    result[cosine(step, old) > .7] = "continued"
    result[cosine(step, new) > .7] = "turned"
    result[norm(step) < 1.5] = "stopped"
    result[~np.isfinite(step).all(-1)] = "lost"
    return result


def paired_turns(a, b, masks, rng):
    out = {}
    for k, use in masks.items():
        if not use.any():
            continue
        d = (b[use] == "turned").astype(float) - (a[use] == "turned")
        ids = rng.integers(len(d), size=(10000, len(d)))
        out[k] = {"delta": float(d.mean()), "ci95": np.quantile(d[ids].mean(1), [.025, .975]).tolist()}
    return out


def speed(steps, truth, use):
    true_dist, model_dist = norm(truth), norm(steps)
    good = use & np.isfinite(model_dist)
    if not good.any():
        return {"valid": 0, "possible": int(use.sum())}
    return {"valid": int(good.sum()), "possible": int(use.sum()),
            "median_px": float(np.median(model_dist[good])), "engine_median_px_same_frames": float(np.median(true_dist[good])),
            "median_step_ratio": float(np.median(model_dist[good] / true_dist[good])),
            "over_20px": int((model_dist[good] > 20).sum())}


def read(source):
    with np.load(source, allow_pickle=False) as rows:
        key = [tuple(s) for s in rows["sites"]]
        assert len(set(k[0] for k in key)) == len(key)
        truth = rows["truth"][..., :2]
        arms = {name: rows[name] for name in rows.files if name not in ("truth", "noop", "sites")}
    captured = {(q["key"], str(q["frame"])): q["values"] for q in map(json.loads, (RUN / "captured_engine.jsonl").read_text().splitlines())}
    qpanel = {(q["key"], str(q["frame"])): q for q in json.loads((RUN / "held_panel.json").read_text())}
    with np.load(ARCHIVE, allow_pickle=False) as saved:
        offsets = dict(zip(saved["keys"], np.r_[0, np.cumsum(saved["lengths"])]))
        previous = saved["pos"][[offsets[name] + int(t) - 2 for name, t in key]]
    anchor = []
    for site in key:
        k = max(qpanel[site]["options"], key=lambda x: x[1])[0]
        branch = captured[site][str(k)]
        assert np.array_equal(truth[len(anchor)], np.asarray(branch["states"])[..., :2])
        anchor.append(branch["anchor"][:2])
    anchor = np.array(anchor)
    engine = xy_delta(truth, np.concatenate((anchor[:, None], truth[:, :-1]), axis=1))
    old = xy_delta(anchor, previous)
    first = engine[:, 0]
    angle = cosine(old, first)
    motion = (norm(old) > 2) & (norm(first) > 2)
    masks = {"near_right_angle": motion & (np.abs(angle) < .3), "reversal": motion & (angle < -.7)}
    result = {"sites": len(key), "turn_panels": {k: int(x.sum()) for k, x in masks.items()}, "arms": {}}
    turns = {}
    for label, array in arms.items():
        i = array[:, 0]
        disp = xy_delta(i, np.concatenate((anchor[:, None], i[:, :-1]), axis=1))
        turns[label] = classify(disp[:, 0], old, first)
        err = norm(xy_delta(i, truth))
        result["arms"][label] = {"turns": {k: {c: int((turns[label][use] == c).sum()) for c in ("turned", "continued", "stopped", "other", "lost")}
                                            for k, use in masks.items()},
                                 "hit_8px_at_game_updates_6_30_60": (err[:, [0, 4, 9]] <= 8).mean(0).tolist(),
                                 "speed_first": speed(disp[:, 0], first, norm(first) > 2),
                                 "speed_next_three": speed(disp[:, 1:4], engine[:, 1:4], norm(engine[:, 1:4]) > 2),
                                 "speed_first_on_reversals": speed(disp[:, 0], first, masks["reversal"])}
    if "scratch" in turns and "native" in turns:
        rng = np.random.default_rng(18846)
        result["paired_turn_gain"] = paired_turns(turns["native"], turns["scratch"], masks, rng)
        steps = {label: xy_delta(arms[label][:, 0, 0], anchor) for label in ("native", "scratch")}
        both = (norm(first) > 2) & np.isfinite(norm(steps["native"])) & np.isfinite(norm(steps["scratch"]))
        result["paired_first_speed"] = {label: speed(step, first, both) for label, step in steps.items()}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=RUN / "held_persistent_half_rows.npz")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    try:
        text = json.dumps(read(args.source), indent=2) + "\n"
    except (FileNotFoundError, BadZipFile) as err:
        parser.exit(2, f"Awaiting complete evaluator rows. {err}\n")
    if args.out:
        args.out.write_text(text)
    print(text, end="")


if __name__ == "__main__":
    main()
