"""Remake the original sampling manifest and define the second set before reading any treatment."""

from .common import np, RR, EV, AM, SEED, save, cohort, samples, info, report, CK, READ, T, reader, torch
import json
import csv


def run():
    L = cohort()
    s = samples()
    ep = s["episode"]
    ts = s["time"]
    n = len(s["prior_p"])
    target, mask = AM.panels(L, ep, ts)
    held = mask["archive_after_seen_change"]
    control = mask["stable_archive"] & ~held
    original = np.stack(np.nonzero(held[:n]), 1)
    prev = list(csv.DictReader(open(READ / "witnessed_returns.csv")))
    assert len(prev) == len(original) == 310 and len(set(ep[original[:, 0]])) == 117
    np.testing.assert_array_equal(np.array([[int(v["s1_sample"]), int(v["slot"])] for v in prev]), original)
    rare = AM.changed_returns(L)

    def insert(a, j):
        return np.r_[a[:n], rare[:, j], a[n:]]

    a, b = insert(ep, 0), insert(ts, 1)
    plan = RR.queries(a, b)
    schedule, *_ = RR.fork_panel(L, False)
    horizon = np.zeros(len(L["ep_T"]), int)
    for e, t in list(plan) + list(schedule):
        horizon[e] = max(t, horizon[e])
    assert n == 4096
    seed = np.random.default_rng(SEED)
    first_games = np.unique(ep[original[:, 0]])
    allowed = (np.arange(len(ep)) >= n) & ~np.isin(ep, first_games)
    pool = np.stack(np.nonzero(held & allowed[:, None]), 1)
    order = seed.permutation(np.unique(ep[pool[:, 0]]))
    second = np.array([pool[seed.choice(np.flatnonzero(ep[pool[:, 0]] == e))] for e in order[:256]])
    assert not np.intersect1d(first_games, ep[second[:, 0]]).size
    changes = np.concatenate((original, second))
    metadata = {}
    for g, ids in enumerate(EV.groups(horizon + 1, lanes=32, limit=2**30)):
        ids = ids[horizon[ids] > 0]
        for lane, e in enumerate(ids):
            metadata[e] = (g, lane, ids)
    rows = []
    for j, (i, c) in enumerate(changes):
        e, t = ep[i], ts[i]
        g, lane, ids = metadata[e]
        requests = [z for eid in ids for z in plan.get((eid, t), ())]
        q = i + int(i >= n) * len(rare)
        assert a[q] == e and b[q] == t
        extra = np.nonzero(control[i])[0]
        stable = seed.choice(extra) if len(extra) else -1
        rows.append([i, c, e, t, int(j >= 310), g, lane, requests.index(q), len(requests), stable])
    rows = np.asarray(rows, int)
    save(
        "panel",
        rows=rows,
        horizon=horizon,
        truth=target[rows[:, 0]],
        masks=mask["clear"][rows[:, 0]],
        episode=ep,
        clock=ts,
    )
    assert T.file_sha256(CK) == json.loads((READ / "s1/results.json").read_text())["checkpoint_sha256"]
    r = reader("cpu")
    for label, pc, vc in [("saved", "generated_p", "generated_v"), ("prior", "prior_p", "prior_v")]:
        j = rows[:310, 0]
        c = rows[:310, 1]
        feat = np.c_[s[pc][j, c], s[vc][j]]
        z = r(torch.tensor(feat).half())["terr"].argmax(1).numpy()
        assert (z == target[j, c]).sum() == (256 if label == "saved" else 126)
    hold = rows[:, 2]
    meta = dict(
        primary=len(original),
        secondary=len(second),
        secondary_pool=len(pool),
        games=len(set(hold)),
        total_requests=len(set(rows[:, 0])),
        distinct_frame_count=len(set(zip(hold, rows[:, 3]))),
        stable=int(sum(rows[:, 9] >= 0)),
        groups=len(set(rows[:, 5])),
        steps=int(sum(rows[rows[:, 5] == k, 3].max() + 1 for k in np.unique(rows[:, 5]))),
        n_by_group=[
            (int(k), int((rows[:, 5] == k).sum()), int(rows[rows[:, 5] == k, 3].max()))
            for k in np.unique(rows[:, 5])
        ],
    )
    info(meta)
    report("manifest", meta)


if __name__ == "__main__":
    run()
