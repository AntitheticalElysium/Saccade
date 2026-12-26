"""How often did the pilot motor see two incompatible instructions on an identical recorded path?
Use actual watched lanes, rewards and historical visibility, not all six possible labels."""

from schedule import plan, get_asked, BASE, read, D
from paired import dump
import numpy as np
import json
import zipfile
from collections import Counter


def main():
    n, order = plan()
    assert n == 5000
    seen = {}
    facts = read(BASE / "20261224_maze_motor/facts.pt")
    draws = get_asked()
    rng = np.random.default_rng([1, 1])
    tables = {3: Counter(), 6: Counter()}
    trials = []
    for visit, idx in enumerate(order):
        lane = visit % 16
        begin = visit // 16 * 1001
        if begin >= 64 * n:
            break
        g, j = int(idx) // 24 + 10, int(idx) % 24
        f = facts[f"maze-v2:{g}:{j}"]
        cnt = int((f["teach"] < 6).any(0).sum())
        goal, r = draws(f["touched"], cnt, rng.integers(cnt), rng)
        if lane % 8 >= 4:
            continue
        L = min(64 * n - begin, 1000)
        t = np.arange(L)
        stats = tables[cnt]
        valid = f["teach"][t, goal[:L]] < 6
        stats["valid"] += int(valid.sum())
        stats["visits"] += 1
        if idx not in seen:
            seen[idx] = (goal, r, L)
            continue
        a, q, before = seen.pop(idx)
        assert before == 1000 and begin >= 160000
        stats["second_visit"] += 1
        b = goal
        previous = f["teach"][t, a[t]]
        join = (previous < 6) & valid
        both = join & (a[t] != b[t])
        change = both & (previous != f["teach"][t, b[t]])
        watched = (f["noticed"][t, a[t]] > 0) & (f["noticed"][t, b[t]] > 0)
        with np.load(BASE / f"20261223_maze_judge/raw/raw-{g:05d}.npz") as z:
            pixels = z[f"{j}_shown_pixels"][:L]
        gaps = t[:, None] - np.maximum.accumulate(np.where(pixels > 0, t[:, None], -10000), axis=0)
        hidden = (gaps[t, a[t]] >= 65) & (gaps[t, b[t]] >= 65) & watched
        q0 = q[:L] == r[:L]
        same = np.minimum.accumulate(q0.astype(int)).astype(bool)
        paid = np.r_[True, q[1:L] > 0]
        paid2 = np.r_[True, r[1:L] > 0]
        start = np.maximum.accumulate(np.where(paid | paid2, t, -1))
        legal = (paid[start] & paid2[start]) & q0[start]
        contrast = change & hidden
        bothold = contrast & same
        sample = {
            "twice_valid": join,
            "different_goal": both,
            "different_target_action": change,
            "both_known": change & watched,
            "both_65": contrast,
            "both_65_same_rewards": bothold,
            "both_65_same_start": contrast & legal,
            "both_65_same_reward_64": contrast & (np.cumsum(~q0) - np.cumsum(~q0)[np.maximum(t - 64, 0)] == 0),
            "known_65_here": valid & (gaps[t, b[t]] >= 65) & (f["noticed"][t, b[t]] > 0),
        }
        for key, s in sample.items():
            stats[key] += int(s.sum())
            stats[key + "_maps"] += int(s.any())
        trials.append([int(idx), cnt, *[int(v.sum()) for v in sample.values()]])
    assert len(seen) + len(trials) == 1969
    ref = json.load(open(D / "exposure.json"))
    for k, stats in tables.items():
        z = ref["choices"][f"redrawn_all_{k}"]
        assert stats["valid"] == z["valid"] and stats["different_target_action"] == z["different_labels"]
        print(k, dict(stats))
    dump("contrast_support", tables)
    np.savez_compressed(D / "contrasts.npz", rows=np.array(trials), metrics=["index", "n", *sample])


if __name__ == "__main__":
    main()
