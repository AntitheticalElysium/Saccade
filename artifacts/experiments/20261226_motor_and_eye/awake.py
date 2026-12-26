"""The operator cannot choose a motor command when Craftax forces NOOP.

Keep those observations in the world and both histories, and withhold
only the unavailable action label. A mask for off-policy imitation. No
state label is ever supplied as a model or gaze input.
"""

from context import TR, D, HERE, MAZE, np
from functools import lru_cache
from unittest.mock import patch
import course, sys, json
from pathlib import Path

prior = TR.WA.exogenous


@lru_cache(None)
def labels(store, shard):
    p = Path(store) / "labels" / f"batch-{shard:06d}.npz" if shard >= 0 else Path("artifacts/eda/s0/s0_train_labels.npz")
    with np.load(p) as z:
        act = z["t_action"]
        lengths = z["ep_T"]
        start = np.r_[0, np.cumsum(lengths)]
        flags = z["s_sleep"]
        ext = z["t_exogenous"]
        assert len(flags) == len(act) + len(lengths)
        return {
            (int(g), int(k)): (act[a:b], ext[a:b], flags[a + i : b + i].astype(bool))
            for i, (g, k, a, b) in enumerate(zip(z["ep_shard"], z["ep_slot"], start[:-1], start[1:]))
        }


@lru_cache(None)
def get(ep):
    rows = labels(ep.store, ep.shard if ep.world else -1)
    actions, ext, asleep = rows[ep.shard, ep.slot]
    assert np.array_equal(actions, D.episode_fields(ep)["actions_taken"].numpy())
    assert np.array_equal(ext, prior(ep))
    return ext.astype(bool), asleep


def exclusion(ep):
    ext, asleep = get(ep)
    return ext | asleep


def check():
    data = D.load_split(TR.load_cfg())["train"]
    rows = {}
    for ep in data:
        ext, asleep = get(ep)
        y = rows.setdefault(ep.store, dict(total=0, original=0, asleep_lost=0, awake=0, controlled_steps=0))
        y["total"] += len(ext)
        y["original"] += int((~ext).sum())
        y["asleep_lost"] += int((~ext & asleep).sum())
        y["awake"] += int((~ext & ~asleep).sum())
        y["controlled_steps"] += int((~asleep).sum())
    print(rows)
    (HERE / "awake.json").write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    assert not MAZE
    if sys.argv[1:] == ["check"]:
        check()
    else:
        with patch.object(TR.WA, "exogenous", exclusion):
            course.main()
