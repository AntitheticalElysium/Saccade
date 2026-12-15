"""Check whether camera/commit agreement survives a full path and whether its motion matches the game."""

import json

import numpy as np

from saccade import data as D
from saccade import train as T

from .common import CAM, ORIG, OUT
from .report import estimate


def load_metadata():
    cfg = T.load_cfg()
    items = json.loads((ORIG / "panels.json").read_text())["panels"]
    groups = {}
    for name in ("ordinary", "load", "replicate"):
        spec = items[name]
        collection = spec["items"][:32] if name == "ordinary" else spec["items"]
        ordered = sorted(collection, key=lambda r: r["length"])
        for first in range(0, len(ordered), 4):
            subset = ordered[first : first + 4]
            warm = 128 if name == "ordinary" else min(e["length"] for e in subset) - 32
            for e in subset:
                groups[e["key"]] = (spec["split"], warm)
    episode_labels = {}
    for split in ("dev", "monitor"):
        path = "dev" if split == "dev" else "train"
        with np.load(T.ROOT / cfg["memory"]["sensor"] / f"s0_{path}_labels.npz") as labels:
            meta = {e.key: e for e in D.load_split(cfg)[split]}
            starts = dict(
                zip(zip(labels["ep_shard"], labels["ep_slot"]), np.r_[0, np.cumsum(labels["ep_T"] + 1)[:-1]])
            )
            pos = labels["s_pos"].astype(int)
            asleep = labels["s_sleep"]
            actions = labels["t_action"]
            row0 = dict(zip(zip(labels["ep_shard"], labels["ep_slot"]), np.r_[0, np.cumsum(labels["ep_T"])[:-1]]))
            entities = [
                (labels["s_" + animal + "_m"], labels["s_" + animal + "_p"])
                for animal in ("zombies", "skeletons", "cows")
            ]
            for key, (s, warm) in groups.items():
                if s != split:
                    continue
                e = meta[key]
                index = (e.shard, e.slot)
                times = starts[index] + warm - 1 + np.arange(32)
                a = actions[row0[index] + warm - 1 + np.arange(32)]
                # Scoring labels only. No movement table is used by the dreaming world.
                delta = np.array([[0, 0], [0, -1], [0, 1], [-1, 0], [1, 0]])[np.clip(a, 0, 4)]
                dest = pos[times] + delta
                blocking = np.zeros(32, bool)
                for mask, xy in entities:
                    blocking |= (mask[times] & (xy[times] == dest[:, None]).all(-1)).any(1)
                causes = np.full(32, "non_move", dtype="U16")
                commanded = (a > 0) & (a <= 4)
                causes[commanded] = "terrain"
                causes[commanded & blocking] = "creature"
                causes[commanded & asleep[times].astype(bool)] = "asleep"
                actual = pos[times + 1] - pos[times]
                causes[actual.any(1)] = "moved"
                episode_labels[key] = (a, actual, causes)
    return episode_labels


def table(rows):
    output = {}

    def paired(label, first, second, denominator):
        x = np.asarray(first, dtype=float)
        y = np.asarray(second, dtype=float)
        result = estimate(x, y, np.asarray(denominator, dtype=float), np.asarray([row["ep"] for row in rows]))
        output[label] = result

    def get(name):
        return np.array([row[name] for row in rows])

    for outcome in (
        "camera_end",
        "terrain_end",
        "both_end",
        "perfect_path",
        "mean_error",
        "correct",
        "terrain_correct",
        "disagree_shift",
        "valid_correct",
        "pruned_step",
    ):
        n = get("steps") if outcome in ("correct", "terrain_correct", "valid_correct") else get("horizon")
        if outcome in ("camera_end", "terrain_end", "both_end", "perfect_path", "mean_error"):
            n = np.ones(len(rows))
        if outcome == "disagree_shift":
            n = get("off_steps")
        if outcome == "pruned_step":
            n = get("pruned_denominator")
        paired(outcome, get("visual_" + outcome), get("none_" + outcome), n)
    output["roots"] = len(set(row["ep"] for row in rows))
    output["paths"] = len(rows)
    output["pose_matches"] = int(get("endpoint").sum())
    output["whole_path_matches"] = int(get("complete").sum())
    output["terminal_paths"] = int(get("any_terminal").sum())
    output["first_miss"] = {}
    for cause in ("moved", "terrain", "creature", "asleep", "non_move"):
        output["first_miss"][cause] = dict(
            misses=int(get("error_" + cause).sum()), at_risk=int(get("opportunity_" + cause).sum())
        )
    return output


def summarize(paths, metadata):
    sets = {}
    for path in paths:
        name = path.stem.split("_")[2]
        with np.load(path) as z:
            raw = dict(z)
        keys = np.rec.fromarrays(
            [raw[k] for k in ("episode", "policy", "driver", "draw")], names="episode,policy,driver,draw"
        )
        labels, ids = np.unique(keys, return_inverse=True)
        for g, label in enumerate(labels):
            if label["policy"] not in ("sample", "native_sample", "engine", "record"):
                continue
            sel = np.flatnonzero((ids == g) & raw["judge_valid"])
            ix = sel[np.argsort(raw["h"][sel])]
            if not len(ix):
                continue
            step = raw["step"][ix]
            actual = raw["actual_step"][ix]
            ep = str(label["episode"])
            if label["policy"] != "engine":
                a, xy, cause = metadata[ep]
                np.testing.assert_array_equal(raw["action"][ix], a)
                np.testing.assert_array_equal(actual, xy)
            else:
                cause = np.full(len(ix), "unknown")
            different = (step != actual).any(1)
            live = np.r_[True, ~np.logical_or.accumulate(raw["ended"][ix])[:-1]]
            risk = np.r_[True, ~np.logical_or.accumulate(different)[:-1]]
            for w in ("ridge", "mub_min"):
                row = dict(
                    ep=ep,
                    steps=len(step),
                    horizon=len(step),
                    off_steps=int(different.sum()),
                    endpoint=bool(raw["pose_match"][ix[-1]]),
                    complete=bool(~different.any()),
                    any_terminal=bool(raw["ended"][ix].any()),
                    pruned_denominator=int(live.sum()),
                )
                for c in ("moved", "terrain", "creature", "asleep", "non_move"):
                    possible = (cause == c) & risk
                    row["opportunity_" + c] = int(possible.sum())
                    row["error_" + c] = int((possible & different).sum())
                for k in ("visual", "none"):
                    prefix = w + "_" + k + "_"
                    assert raw[prefix + "evaluated"][ix].all()
                    inferred = CAM.DELTA[raw[prefix + "camera_t"][ix]]
                    cls = CAM.DELTA[raw[prefix + "camera_c"][ix]]
                    good = (inferred == step).all(1)
                    end = (inferred - step).sum(0)
                    alt = (cls - step).sum(0)
                    row.update(
                        {
                            k + "_" + field: val
                            for field, val in dict(
                                camera_end=bool(~end.any()),
                                terrain_end=bool(~alt.any()),
                                both_end=bool(~end.any() and ~alt.any()),
                                perfect_path=bool(good.all()),
                                mean_error=float(np.abs(end).sum()),
                                correct=int(good.sum()),
                                terrain_correct=int((cls == step).all(1).sum()),
                                valid_correct=int((good & raw[prefix + "conf"][ix]).sum()),
                                disagree_shift=int((good & different).sum()),
                                pruned_step=int((good & live).sum()),
                            ).items()
                        }
                    )
                for cohort in (name, "combined"):
                    sets.setdefault("/".join([cohort, label["policy"], w]), []).append(row)
                    if label["driver"] == w:
                        sets.setdefault("/".join([cohort, label["policy"], w, "driver"]), []).append(row)
    return {k: table(rows) for k, rows in sets.items()}


def main():
    paths = sorted(OUT.glob("dream_*_visual_none.npz"))
    report = summarize(paths, load_metadata())
    (OUT / "trajectory.json").write_text(json.dumps(report, indent=1, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
