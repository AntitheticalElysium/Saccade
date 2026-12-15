"""Determine support and split identities for the full locked draw without loading any checkpoint."""

from pathlib import Path
import json
import numpy as np
from saccade.eval import ap1_metrics as Q, ap1_replay as R, s1 as S
from saccade import train as T, data as D

here = Path(__file__).parent


def main():
    bank = dict(np.load(S.LABELS / "s0_dev_labels.npz"))
    probe = np.load(S.LABELS / "s0_train400_labels.npz")
    split = D.load_split(T.load_cfg())

    def identities(rows):
        return set(zip(rows["ep_shard"], rows["ep_slot"]))

    tr = identities(probe)
    dv = identities(bank)
    assert len(tr) == 400 and len(dv) == 1009
    assert not tr & dv
    assert dv == {(e.shard, e.slot) for e in split["dev"]}
    cohort = {s: len(tr & {(e.shard, e.slot) for e in x}) for s, x in split.items()}
    rng = np.random.default_rng(0)
    lens = bank["ep_T"]
    ep = rng.choice(len(lens), 30000, p=lens / lens.sum())
    ts = np.array([rng.integers(1, 1 + lens[e]) for e in ep])
    n = R.CONTROLS
    _, masks = Q.panels(bank, ep[:n], ts[:n])
    assert np.array_equal(masks["clear"], masks["unseen"] | masks["recent"] | masks["archive"])
    assert np.array_equal(masks["archive"], masks["stable_archive"] | masks["archive_changed"])
    assert np.array_equal(masks["archive"], masks["exact_archive"] | masks["shifted_archive"])
    assert sum(masks[q].sum() for q in masks if q.startswith("gap_")) == masks["archive"].sum()
    exposure = {k: dict(cells=int(v.sum()), games=len(set(ep[:n][v.any(1)]))) for k, v in masks.items()}
    schedule, facts, roots = R.fork_panel(bank, False)
    offsets = np.r_[0, np.cumsum(lens + 1)[:-1]]
    for (e, t), i in schedule.items():
        a = bank["t_action"][offsets[e] - e + t - 1]
        assert a == roots[i]["recorded"]
        assert np.array_equal(bank["s_pos"][offsets[e] + t - 1], facts["initial"][i])
        if a < 6:
            assert np.array_equal(bank["s_pos"][offsets[e] + t], facts["pos"][i, a, 0])
    delta = facts["pos"][:, 1:5, 0] - facts["initial"][:, None]
    moves = delta.any(-1)
    agent_moved = bank["s_pos"][offsets[ep] + ts] != bank["s_pos"][offsets[ep] + ts - 1]
    row = offsets[ep] - ep + ts - 1
    active = np.isin(bank["t_action"][row], [1, 2, 3, 4])
    report = dict(
        train400=cohort,
        episodes=len(lens),
        dev_transitions=int(lens.sum()),
        n_draws=len(ts),
        unique=len(set(zip(ep, ts))),
        sample_games=len(set(ep)),
        paired=n,
        paired_cells=exposure,
        open=int((active & agent_moved.any(1)).sum()),
        blocked=int((active & ~agent_moved.any(1)).sum()),
        death_draws=int(bank["t_terminated"][row].sum()),
        death_total=int(bank["t_terminated"].sum()),
        engine=dict(
            games=len(schedule),
            mixed=int((moves.any(1) & ~moves.all(1)).sum()),
            two_open=int((moves.sum(1) > 1).sum()),
        ),
    )
    hidden = []
    for e, case in enumerate(Q.G.episode_grids(bank)):
        _, _, ages, change, _ = Q.exposure(case, np.arange(1, len(case["pos"])))
        hidden.append(int(((ages > 8) & change).sum()))
    report["all_dev_different_on_return"] = dict(cells=sum(hidden), games=int(np.count_nonzero(hidden)))
    extra = Q.changed_returns(bank)
    assert len(extra) == sum(hidden) and np.all(extra[:, 1] - extra[:, 3] > 8)
    assert np.all(extra[:, 5] != extra[:, 6])
    report["all_dev_different_on_return"]["distinct_frames"] = len(set(map(tuple, extra[:, :2])))
    report["all_dev_different_on_return"]["smoke_count"] = int((extra[:, 0] < 12).sum())
    (here / "census.json").write_text(json.dumps(report, indent=1) + "\n")
    print(report)


if __name__ == "__main__":
    main()
