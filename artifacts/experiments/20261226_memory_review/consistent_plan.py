"""Pick a legal alternate cue with the same actions, observations, and realized rewards through the matched frame."""

import numpy as np
from cue_design import D, CACHE, PICK, data, Z
from experience import get_asked
from paired import dump


def design(i):
    m, w, lab, loc, colours = data(i)
    g, j = int(Z["g"][i]), int(Z["j"][i])
    with np.load(CACHE / f"20261223_maze_judge/raw/raw-{g:05d}.npz") as a:
        touch = a[f"{j}_touched"].astype(int)
    goal = m["goal"]
    rewards = np.r_[0, Z["reward"][i]]
    assert np.array_equal((touch >> goal) & 1, rewards[1:])
    ix = (w[:, None] + np.arange(8, 64)[None, :]).flatten()
    rank = []
    for t in np.r_[0, 1 + np.flatnonzero(rewards[1:-1])]:
        for o in range(6):
            if o == goal[t] or (t and touch[t - 1] >> o & 1):
                continue
            ys, bonus = get_asked()(touch[t:], 6, o, np.random.default_rng([555, i, int(t), o]))
            new = np.r_[goal[:t], ys]
            simultaneous = np.r_[rewards[: t + 1], bonus[1:]]
            first = np.flatnonzero(simultaneous != rewards)
            end = int(first[0]) if len(first) else 1000
            valid = (ix >= t) & (ix < end) & (m["other"][ix] == o) & (new[ix] == o) & (new[ix] != goal[ix])
            good = valid & m["choice"][ix]
            ok = valid & m["eligible"][ix]
            rank.append(((int(good.sum()), int(ok.sum()), -int(t), -o), int(t), o, end, new, simultaneous))
    key, t, o, end, new, r = max(rank, key=lambda v: v[0])
    assert np.array_equal(r[:end], rewards[:end])
    assert np.array_equal(new[:t], goal[:t])
    assert np.array_equal((touch >> new[:-1]) & 1, r[1:])
    return dict(
        start=t,
        object=o,
        end=end,
        count=key[0],
        second=key[1],
        sequence=new.astype(np.uint8),
        rewards=r.astype(np.float32),
    )


if __name__ == "__main__":
    entries = {str(i): design(i) for i in PICK}
    for i, d in entries.items():
        print(i, [d[k] for k in ("start", "object", "end", "count", "second")])
    print("all", sum(d["count"] for d in entries.values()))
    np.savez_compressed(
        D / "legal.npz", **{f"{i}_{k}": a[k] for i, a in entries.items() for k in ("sequence", "rewards")}
    )
    dump(
        "legal", {i: {k: v for k, v in a.items() if k not in ("sequence", "rewards")} for i, a in entries.items()}
    )
