"""Recreate actual gaze credit sites with the training sampler and trace without loading RGB.
Reward bins are static in this run. Verify the stream, queued UID, time, bootstrap and uniform gaze."""

from .common import W, D, S, np, make, dump, save, json, C
from saccade.predictive_eye import select_sites, TRACE


def run():
    m, cfg, _ = make()
    records = np.memmap(W / "predictive_gaze.bin", dtype=TRACE, mode="r")
    logs = [
        json.loads(s) for s in (W / "predictive_gaze.jsonl").read_text().splitlines() if "passed" not in s
    ]
    eps = D.load_split(cfg)["train"]
    fl = np.load(S.LABELS / "s0_train_labels.npz")
    source = {
        k: fl[k]
        for k in [
            "s_pos",
            "s_zombies_p",
            "s_zombies_m",
            "t_reward",
            "t_terminated",
            "ep_T",
            "ep_shard",
            "ep_slot",
        ]
    }
    ids = {(a, b): i for i, (a, b) in enumerate(zip(source["ep_shard"], source["ep_slot"]))}
    split = np.array([ids[e.shard, e.slot] for e in eps])
    lengths = source["ep_T"].astype(int)
    assert all(e.T == lengths[i] for e, i in zip(eps, split))
    tstart = np.r_[0, np.cumsum(lengths)[:-1]]
    sstart = tstart + np.arange(len(lengths))
    for e, slot in zip(eps, split):
        f = D.episode_fields(e)
        sl = slice(tstart[slot], tstart[slot] + e.T)
        np.testing.assert_array_equal(f["rewards"].numpy(), source["t_reward"][sl])
        np.testing.assert_array_equal(f["terminated"].numpy(), source["t_terminated"][sl])
    rel = source["s_zombies_p"].astype(np.int16) - source["s_pos"][:, None].astype(np.int16)
    visible = source["s_zombies_m"] & (np.abs(rel) <= [3, 4]).all(-1) & rel.any(-1)
    counts = visible.sum(1)
    zloc = (31 + rel @ [9, 1]).clip(0, 62)
    coverage = np.abs(C.CENTRES.numpy()[:, None, :] - np.indices((7, 9)).reshape(2, 63).T[None]).max(2) <= 1
    n = cfg["data"]["streams"]
    p = cfg["data"]["context_prefix"]
    streams = D.Streams(eps, n, p, seed=1)
    # Batch adjacent draws of the original uniform tape, stopping at every stream reset.
    fr = labels = 0
    targets = []
    training = []
    chapter = []
    for h, r in enumerate(logs):
        steps = r["chunk_frames"] // n
        part = records[fr : fr + n * steps].reshape(n, steps)
        rows = np.empty((n, steps), int)
        before = np.empty_like(rows)
        prior_windows = np.empty_like(rows)
        for i in range(n):
            j = 0
            while j < steps:
                (e, uid), t = streams.cur[i], streams.t[i]
                size = min(steps - j, eps[e].T + 1 - t)
                xy = D.fixation_prior(streams.rng, (size,))
                take = slice(j, j + size)
                prior_windows[i, take] = (xy[:, 0] - 1) * 7 + xy[:, 1] - 1
                rows[i, take] = split[e]
                before[i, take] = uid
                j += size
                streams.t[i] = t + size
                if t + size > eps[e].T:
                    streams.cur[i], streams.t[i] = streams._pull(), 0
        assert np.array_equal(part["episode"], before)
        ts = part["time"].astype(int)
        assert (ts <= lengths[rows]).all()
        if not r["served_version"]:
            np.testing.assert_array_equal(part["window"], prior_windows)
        ix = sstart[rows] + ts
        # Ensure relative time in the gaze tape matches the exact replay of the stream.
        assert np.array_equal(
            ts[:, -1], np.where(np.array(streams.t) == 0, lengths[rows[:, -1]], np.array(streams.t) - 1)
        )
        assert ((np.diff(ts) == 1) | (ts[:, 1:] == 0)).all()
        visits = counts[ix]
        covered = (visible[ix] & coverage[part["window"][..., None], zloc[ix]]).sum()
        training.append([visits.sum(), covered])
        if r["labels"] > labels:

            def pad(a):
                return np.pad(a, ((0, 0), (p, 0)))

            prev = tstart[rows] + np.maximum(0, ts - 1)
            chunk = dict(
                valid=pad(np.ones_like(ts, bool)),
                ts=pad(ts),
                episode=pad(before),
                reward=pad(np.where(ts > 0, source["t_reward"][prev], 0).astype("f")),
                terminated=pad((ts > 0) & source["t_terminated"][prev]),
            )
            seed = 1000003 + 17 * h
            keep = select_sites(chunk, m, p, 16, np.random.default_rng(seed + 1))
            assert len(keep) == r["labels"] - labels == 16
            b, j = keep.T
            rw = chunk["reward"][b, j + 1]
            done = chunk["terminated"][b, j + 1]
            f = ix[b, j - p]
            arm = np.arange(16) >= 8
            targets.append(
                np.column_stack(
                    [
                        np.repeat(h, 16),
                        rows[b, j - p],
                        ts[b, j - p],
                        rw,
                        done,
                        arm,
                        visits[b, j - p] > 0,
                        part["window"][b, j - p],
                    ]
                )
            )
            labels += len(keep)
        fr += n * steps
        if fr % 2560000 == 0:
            v, hits = np.sum(training, 0)
            chapter.append(dict(frames=fr, exposures=v, hits=hits, coverage=hits / v))
            print(fr, v, hits, round(hits / v, 3), flush=True)
            training = []
    assert fr == len(records) == 25600000 and labels == 96928
    X = np.concatenate(targets)

    def stats(z):
        return dict(
            n=len(z),
            unique=len(np.unique(z[:, 1:3], axis=0)),
            terminal=int(z[:, 4].sum()),
            changed=int(((z[:, 4] == 0) & (z[:, 3] != 0)).sum()),
            negative=int(((z[:, 4] == 0) & (z[:, 3] < 0)).sum()),
            zombie=int(z[:, 6].sum()),
        )

    save("sites", table=X)
    stats_by = {
        key: stats(y)
        for key, y in [
            ("all", X),
            ("initial", X[:608]),
            ("death", X[X[:, 4] == 1]),
            ("change", X[(X[:, 4] == 0) & (X[:, 3] != 0)]),
            ("quiet", X[(X[:, 4] == 0) & (X[:, 3] == 0)]),
            ("uniform", X[X[:, 5] == 0]),
            ("stratified", X[X[:, 5] == 1]),
        ]
    }
    print(stats_by)
    dump("teaching", dict(acquisition=chapter, sites=stats_by))


if __name__ == "__main__":
    run()
