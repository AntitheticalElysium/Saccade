"""Exposure accounting for an unchanged continuation. No agent is run and no training is launched.
First verify all available chronology and label counts to 5,000. Then project 5,001 to 10,000.
"""

from schedule import plan, get_asked, BASE, read, D
from paired import np, dump, json
from collections import defaultdict, Counter
from functools import lru_cache


@lru_cache(None)
def gaps(g, j):
    with np.load(BASE / f"20261223_maze_judge/raw/raw-{g:05d}.npz") as z:
        p = z[f"{j}_shown_pixels"][:1000]
    t = np.arange(1000)[:, None]
    return (t - np.maximum.accumulate(np.where(p > 0, t, -10000), axis=0)).astype(np.int16)


def scenario():
    out = defaultdict(Counter)
    worlds = defaultdict(set)
    rng = np.random.default_rng(1)
    episodes = []
    # Crossing each permutation boundary occurs within lane 0 of a 64-step block.
    epochs = [0, *(180 * 1001 * i for i in (1, 2, 3))]

    def seat(x):
        return x // 64 * 1024 + x % 64

    for k, start in enumerate(epochs):
        episodes.extend(rng.permutation(2880)[::-1])
        if k < len(epochs) - 1:
            for i in range(seat(start), seat(epochs[k + 1]), 200000):
                rng.integers(1, 8, (min(seat(epochs[k + 1]) - i, 200000), 2))
    n, checked = plan()
    assert n == 5000
    np.testing.assert_array_equal(episodes[: len(checked)], checked)
    facts = read(BASE / "20261224_maze_motor/facts.pt")
    seen = defaultdict(list)
    gen = np.random.default_rng([1, 1])
    draw = get_asked()
    for visit, index in enumerate(episodes):
        lane = visit % 16
        start = visit // 16 * 1001
        if start >= 640000:
            break
        g, j = int(index) // 24 + 10, int(index) % 24
        f = facts[f"maze-v2:{g}:{j}"]
        n = int((f["teach"] < 6).any(0).sum())
        order, reward = draw(f["touched"], n, gen.integers(n), gen)
        if lane % 8 >= 4:
            continue
        t = np.arange(1000)
        goal = order[:1000]
        allcmd = f["teach"][:1000, :n].astype(int)
        correct = allcmd[t, goal]
        known = f["noticed"][:1000, :n] > 0
        eligible = known & (gaps(g, j) >= 65) & (allcmd < 6)
        buried = eligible[t, goal]
        paid = reward[1:] > 0
        counts = (np.eye(n, dtype=int)[goal] * paid[:, None]).cumsum(0)
        earlier = np.vstack([np.zeros((1, n)), counts[:-1]]) > 0
        contact = (f["touched"][:1000, None].astype(int) >> np.arange(n)) & 1
        prev = np.maximum.accumulate(np.where(contact > 0, t[:, None], -2), axis=0)
        before = np.vstack([np.full((1, n), -2), prev[:-1]])
        began = np.maximum.accumulate(np.where(reward[:-1] > 0, t, 0))
        possible = before < began[:, None] - 1
        # The real goal must itself be a legal continuation through every decision here.
        assert possible[t, goal].all()
        alt = (allcmd != correct[:, None]) & eligible & possible & buried[:, None]
        diff = np.zeros((4, 1000), bool)
        for old, y in seen[index]:
            previous = allcmd[t, old]
            keep = (previous < 6) & (correct < 6)
            change = (correct != previous) & keep
            strict = change & eligible[t, old] & buried
            same = np.minimum.accumulate(reward[:-1] == y[:-1]).astype(bool)
            diff |= np.array([(old != goal) & keep, change, strict, strict & same])
        seen[index].append((goal.copy(), reward.copy()))
        for tag, lo, hi in [("0-5k", 0, 320000), ("5-10k", 320000, 640000)]:
            on = (start + t >= lo) & (start + t < hi)
            if not on.any():
                continue
            block = tag + "_" + str(n)
            stats = out[block]
            for key, m in {
                "valid": correct < 6,
                "contacts": paid,
                "hidden65": buried,
                "revisit_different_goal": diff[0],
                "new_label": diff[1],
                "hidden_pair": diff[2],
                "matched_pair": diff[3],
                "eligible_branch": alt.any(1),
                "unpaid_branch": (alt & ~earlier & ~earlier[t, goal, None]).any(1),
            }.items():
                count = int((m & on).sum())
                stats[key] += count
                if count > 0:
                    worlds[block, key].add(int(index))
    for (block, q), v in worlds.items():
        out[block][q + "_maps"] = len(v)
    assert out["0-5k_6"]["valid"] == 1271239 and out["0-5k_3"]["valid"] == 1285817
    assert out["0-5k_6"]["matched_pair"] == 1785 and out["0-5k_3"]["matched_pair"] == 696
    assert out["0-5k_6"]["hidden_pair"] == 18575 and out["0-5k_6"]["contacts"] == 2486
    assert out["0-5k_6"]["new_label"] == 86444
    for k, a in out.items():
        print(k, dict(a))
    dump("future_counts", dict(out))


if __name__ == "__main__":
    scenario()
