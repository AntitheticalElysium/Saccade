"""Project expert decisions onto a pre-existing AP1 stream without touching its sequence.

The world sees exactly the chunk emitted by D.Streams.next. No teacher
entry is added to the chunk. The separate binding is read only by the
loss after decisions have been computed.
"""

from context import D, WA, np, ROOT, fingerprint, save, torch, MODE, configuration
from unittest.mock import patch
from functools import lru_cache
import awake


@lru_cache(None)
def eligible(ep):
    noise, forced = awake.get(ep)
    assert len(noise) == len(forced) == ep.T
    return ~noise & ~forced


def controlled(ep):
    # DEV evaluation must not fall through to the train label file.
    if ep.world or D.episode_fields(ep)["split"] == "train":
        return eligible(ep)
    labels = ROOT / "artifacts/eda/s0/s0_dev_labels.npz"
    return dev_masks(labels)[ep.shard, ep.slot]


@lru_cache(None)
def dev_masks(labels):
    with np.load(labels) as z:
        p = np.r_[0, np.cumsum(z["ep_T"])]
        exclude = z["t_exogenous"]
        sleep = z["s_sleep"]
        return {
            (int(a), int(b)): ~(exclude[j:k].astype(bool) | sleep[j + i : k + i].astype(bool))
            for i, (a, b, j, k) in enumerate(zip(z["ep_shard"], z["ep_slot"], p[:-1], p[1:]))
        }


def lesson(streams, steps):
    pull = D.gather
    labels = []

    def observe(eps, records, sensor):
        c = pull(eps, records, sensor)
        # Keep the binding outside the model and store. Never index a terminal command.
        teacher = np.full((len(records), steps), 17, dtype=np.int64)
        for i, row in enumerate(records):
            offset = len(row) - steps
            assert offset == streams.prefix
            for j, (k, uid, t, *_) in enumerate(row[offset:]):
                ep = eps[k]
                if t < ep.T and eligible(ep)[t]:
                    assert c["valid"][i, offset + j] and c["ts"][i, offset + j] == t
                    teacher[i, j] = int(c["action"][i, offset + j])
        labels.append(teacher)
        return c

    with patch.object(D, "gather", observe):
        c = streams.next(steps)
    assert len(labels) == 1 and "teach" not in c
    return c, labels[0]


def build(eps, n, P, seed, cfg):
    return D.Streams(eps, n, P, seed, sensor=cfg["memory"]["sensor"], corpora=cfg["data"]["corpora"])


def audit():
    cfg = configuration(MODE)
    d = cfg["data"]
    P = d["context_prefix"]
    eps = D.load_split(cfg)["train"]
    a = build(eps, 16, P, 1, cfg)
    b = build(eps, 16, P, 1, cfg)
    c = WA.Lessons(eps, 16, P, 1, cfg["memory"]["sensor"], d["corpora"])
    start = None
    totals = []
    # Both changes of length. Restart at a point where active world IDs
    # need not appear at the start of the prefix.
    for t in [256] * 3 + [64] * 12 + [256] * 3 + [64] * 8:
        untouched = a.next(t)
        obs, y = lesson(b, t)
        with patch.object(WA, "exogenous", awake.exclusion):
            ref = c.next(t)
        expected = ref.pop("teach")[:, P:]
        assert set(ref) == set(untouched) == set(obs)
        for k, v in untouched.items():
            assert np.array_equal(v, obs[k]) and np.array_equal(v, ref[k]), k
        assert np.array_equal(expected, y)
        assert fingerprint(a.state()) == fingerprint(b.state())
        rows = np.array([0, 1, 2, 3, 8, 9, 10, 11])
        totals.append(
            [int(t), int((y != 17).sum()), int((y[rows] != 17).sum()), int(untouched["first"][:, P:].sum())]
        )
        if len(totals) == 3:
            b = build(eps, 16, P, 751, cfg)
            b.load_state(a.state())
            start = fingerprint(b.state())
    assert not torch.cuda.is_initialized()
    report = dict(
        rows=totals, totals=np.sum(totals, axis=0), pools=a.pool, load=start, final=fingerprint(b.state())
    )
    print(report)
    save("stream_check", report)


if __name__ == "__main__":
    audit()
