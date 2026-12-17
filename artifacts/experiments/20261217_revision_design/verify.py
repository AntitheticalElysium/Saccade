"""Recompute a subset from time-ordered dictionaries. Verify every DEV mask and all reported rates."""

from collections import Counter, defaultdict
import json
import numpy as np
from census import ROOT, OFF, ACTIONS, dev, persistent

data = np.load(ROOT / "counts.npz")
doc = json.loads((ROOT / "results.json").read_text())


def check_counts():
    for mode in ["dev", "origin", "yield"]:
        d = doc[mode]
        names = list(data["dev_names"])
        tags = [mode] if mode == "dev" else [mode + str(i) for i in range(4)]
        raw = np.stack([data[g + "_counts"] for g in tags])
        np.testing.assert_array_equal(raw.sum((0, 1)), [d["raw"][k] for k in names])
        np.testing.assert_array_equal((raw > 0).sum((0, 1)), [d["positive_worlds"][k] for k in names])
        for family in ("active", "passive"):
            mat = np.stack([data[g + "_" + family].sum(0) for g in tags]).sum(0)
            v = d["contrasts"][family]
            assert mat.sum((0, 1)).tolist() == v["total"]
            assert np.minimum(mat[..., 0], mat[..., 1]).sum() == v["command_prior_pairs"]
            if family == "active":
                assert np.minimum(mat[..., 2], mat[..., 3]).sum() == v["single_pairs"]
                assert v["total"] == [
                    d["raw"][k]
                    for k in (
                        "active_changed",
                        "active_blocked",
                        "active_single_changed",
                        "active_single_blocked",
                    )
                ]
            else:
                assert mat[..., 0].sum() == d["raw"]["passive_unique"]
                assert not mat[:, [11, 12, 15], 3].any()
        for col in ["counts", "actions"]:
            assert all((data[g + "_" + col] >= 0).all() for g in tags)
        w = np.array([1.0] if mode == "dev" else doc["weights"])
        sums = dict(zip(names, (raw * w[:, None, None]).sum((0, 1))))
        for key, v in d["rates"].items():
            n = key
            den = "witnessed"
            if key in ["over_512", "over_1024"]:
                den = "archive"
            elif key.endswith("per_million"):
                n = dict(
                    passive_per_million="passive_unique",
                    attempt_pairs_per_million="paired_later",
                    return_per_million="witnessed",
                )[key]
                den = "steps"
            elif key.startswith("first") or key.endswith("share") or key.endswith("episode"):
                n = dict(
                    first_unrefreshed="first_life_unrefreshed",
                    natural_share="external_unique",
                    passive_share="passive_unique",
                    stale_episode="stale_pose_events",
                ).get(key, key)
                den = "events"
            elif key in ["load", "archive_load", "changed_load", "flushed_load", "prevalence"]:
                n, den = dict(
                    load=("over", "steps"),
                    archive_load=("archive_over", "archive"),
                    flushed_load=("archive_over_flush", "archive"),
                    changed_load=("witness_over", "witnessed"),
                    prevalence=("witnessed", "archive"),
                )[key]
            value = sums[n] / sums[den] * (1e6 if key.endswith("per_million") else 100)
            if "phase_" in key:
                value /= int(key.split("_")[-1])
            np.testing.assert_allclose(v["estimate"], value)
            assert v["ci"][0] <= v["estimate"] <= v["ci"][1]
        print(mode, len(d["rates"]), "rates OK")


def independent(name, j, args):
    pos, frames, face, act, dead, sleep, *_ = args
    old = {}
    rows = defaultdict(list)
    archive = {}
    latest_pose = {}
    counts = Counter()
    checks = defaultdict(set)
    seen = set()
    life = 0
    for t, (x, y) in enumerate(pos.tolist()):
        if t >= 5:
            seen.add(tuple(pos[t - 5]))
        if t and dead[t - 1]:
            life += 1
        for c in np.flatnonzero((frames[t] > 1) & (frames[t] < 32) & (np.arange(63) != 31)):
            u, v = OFF[c]
            key = (x + u, y + v)
            now = int(frames[t, c])
            rows[key].append((t, now, life))
            if key in old:
                when, previous, birth = old[key]
                if t - when > 8:
                    counts["archive"] += 1
                    counts["archive_over"] += len(seen) > 256
                if previous != now:
                    if t - when > 8:
                        counts["changed_return"] += 1
                    ex = (previous in (11, 12) and now == 7) or (previous == 15 and now == 16)
                    imm = t == when + 1 and life == birth
                    passive = ex and imm and int(act[when]) not in ACTIONS
                    archive[key] = (t, life, x, y, passive)
                elif t - when > 8 and key in archive:
                    at, life0, x0, y0, passive = archive[key]
                    event = (key, at)
                    checks["events"].add(event)
                    counts["witnessed"] += 1
                    counts["prior_life"] += life0 != life
                    counts["one_sighting"] += when == at
                    counts["last_prior_life"] += life != birth
                    for n in (64, 256):
                        counts[f"phase_{n}"] += max(0, n - (t - at))
                    conflict = latest_pose.get((key, c), now) != now
                    counts["stale_pose"] += conflict
                    if passive:
                        checks["passive_unique"].add(event)
                        if (x0, y0) != (x, y):
                            checks["passive_cross_unique"].add(event)
                            counts["passive_cross_one"] += when == at
                        if conflict:
                            checks["stale_pose_passive"].add(event)
            old[key] = (t, now, life)
            latest_pose[(key, c)] = now
    # Independent future scan for each address, recording the next return before the next change.
    h = np.zeros((17, 17, 4), int)
    for key, events in rows.items():
        later = False
        for m in range(len(events) - 2, -1, -1):
            t, kind, born = events[m]
            u, next_kind, born_next = events[m + 1]
            command = int(act[t])
            if born == born_next and command in ACTIONS and not sleep[t] and tuple(face[t]) == key:
                if (
                    u == t + 1
                    and next_kind != kind
                    and not ((kind in (11, 12) and next_kind == 7) or (kind == 15 and next_kind == 16))
                ):
                    if later:
                        h[command, kind, 0] += 1
                    if m + 2 < len(events) and events[m + 2][0] - u > 8 and events[m + 2][1] == next_kind:
                        h[command, kind, 2] += 1
                if u > t + 1 and next_kind == kind:
                    dr, dc = np.subtract(key, pos[t + 1])
                    if abs(dr) <= 3 and abs(dc) <= 4 and (dr or dc) and frames[t + 1, 31 + dr * 9 + dc] >= 32:
                        if later or u - t > 8:
                            h[command, kind, 1] += 1
                        if u - t > 8:
                            h[command, kind, 3] += 1
            later = kind == next_kind and (later or u - t > 8)
    np.testing.assert_array_equal(data[name + "_active"][j], h)
    for k, v in checks.items():
        counts[k] = len(v)
    ref = dict(zip(data[name + "_names"], data[name + "_counts"][j]))
    for k in "archive archive_over changed_return witnessed events one_sighting prior_life last_prior_life phase_64 phase_256 stale_pose passive_unique passive_cross_unique passive_cross_one stale_pose_passive".split():
        assert counts[k] == ref[k], (name, j, k, counts[k], ref[k])


def full():
    from saccade.eval import ap1_metrics as am

    labels = dict(np.load("artifacts/eda/s0/s0_dev_labels.npz"))
    names = list(data["dev_names"])
    for j, g in enumerate(am.G.episode_grids(labels)):
        terrain, clear, gap, changed, _, seen = am.exposure(g, np.arange(len(g["pos"])), include_history=True)
        old = clear & (gap > 8)
        for key, mask in dict(
            clear=clear,
            archive=old,
            witnessed=old & ~changed & seen,
            changes=changed,
            changed_return=changed & old,
        ).items():
            assert mask.sum() == data["dev_counts"][j, names.index(key)], (key, j)
    print("All original DEV episodes agree with S1 masks")
    for j, (_, args) in enumerate(dev()):
        if j in (0, 5, 100, 303, 1008):
            independent("dev", j, args)
    for m in ["origin", "yield"]:
        for i in range(4):
            for j, args in enumerate(persistent(m, i)):
                if j in (0, 127):
                    independent(m + str(i), j, args)
            print(m, i, "two chronological checks OK")
    # Check the revised scans retained every count from the initial aggregate pass, when available.
    prior = ROOT / "run/counts_first.npz"
    if prior.exists():
        with np.load(prior) as x:
            for name in doc["origin"]["group"] | doc["yield"]["group"] | doc["dev"]["group"]:
                idx = [list(data[name + "_names"]).index(k) for k in x[name + "_names"]]
                np.testing.assert_array_equal(data[name + "_counts"][:, idx], x[name + "_counts"])
        print("First-pass counts unchanged")


if __name__ == "__main__":
    import sys

    check_counts()
    if "--full" in sys.argv:
        full()
