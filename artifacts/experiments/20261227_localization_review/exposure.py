"""What did the pilot actually see before each saved state? No image or network run."""

from pathlib import Path
import os
import sys
import torch
import numpy as np
import time
import json
from unittest.mock import patch

H = Path(__file__).resolve().parent
sys.path.insert(0, str(H.parent / "20261225_grown_together/arm/maze"))
from saccade import data as D, watch as W  # noqa: E402

P = D.ROOT / "artifacts/saccade_asking_maze/p1_world1"


def get(age):
    return torch.load(P / f"ckpt_{age:02d}.pt", map_location="cpu", weights_only=False, mmap=True)


def main():
    assert os.getenv("CUDA_VISIBLE_DEVICES") == ""
    cfg = get(1)["cfg"]
    d = cfg["data"]
    eps = D.load_split(cfg)["train"]
    teacher = W.Lessons(eps, d["streams"], 8, 1, None, corpora=d["corpora"])
    reference = D.Streams(eps, d["streams"], 8, 1, None, corpora=d["corpora"])
    info = W.facts()
    # Verify the exact annotation interface on a real block.
    y = teacher.next(64)
    src = reference.next(64)
    assert all(np.array_equal(v, y[k]) for k, v in src.items() if k not in ("reward", "felt"))
    assert np.array_equal(y["felt"][:, :, :3], src["felt"][:, :, :3])
    teacher = W.Lessons(eps, d["streams"], 8, 1, None, corpora=d["corpora"])
    errors = []
    data = {}
    for j, e in enumerate(eps):
        f = info[e.key]
        n = len(f["colours"])
        assert (f["teach"] < 6).any(0).sum() == n
        bit = f["touched"].numpy().astype(np.int64)
        prev = np.r_[0, bit[:-1]]
        newly = bit & ~prev
        asked = f["goal"].numpy().astype(np.int64)
        original = np.r_[False, (bit >> asked[:-1] & 1) == 1]
        truth = D.episode_fields(e)["rewards"].numpy()
        assert np.isin(truth, [0.0, 1.0]).all()
        for z in np.flatnonzero(truth != original[1:]):
            errors.append(
                dict(ep=e.key, t=int(z), reward=float(truth[z]), touched=int(bit[z]), goal=int(asked[z]))
            )
        original = np.r_[False, truth.astype(bool)]
        data[j] = n, original, np.r_[False, newly != 0], np.r_[False, bit != 0], asked
        if j % 100 == 0:
            D.shard.cache_clear()
    D.shard.cache_clear()
    (H / "exposure_warnings.json").write_text(json.dumps(errors, indent=1) + "\n")
    print("disagreements", len(errors), "not_at_start", sum(v["t"] != 0 for v in errors), flush=True)
    print("checked", len(eps), "training maps", flush=True)
    count = np.zeros((2, 9), dtype=np.int64)
    names = (
        "frames",
        "valid_rewards",
        "contact",
        "fresh",
        "recorded",
        "redrawn",
        "both",
        "changed_goal",
        "without",
    )
    out = {}
    tic = time.monotonic()
    # Skip materializing video and teacher arrays. Each of those is a
    # deterministic index lookup after the same stream draws.
    with patch.object(D, "gather", lambda eps, rows, sensor: rows):
        for u in range(1, 10001):
            rows = D.Streams.next(teacher, 64)
            for v in rows:
                tick = 8
                while tick < len(v):
                    j, uid, t, *_ = v[tick]
                    length = min(len(v) - tick, eps[j].T + 1 - t)
                    assert v[tick + length - 1][1:3] == (uid, t + length - 1)
                    key = slice(t, t + length)
                    n, truth, fresh, seen, orig = data[j]
                    ask = teacher.visits[uid]["goal"]
                    hit = teacher.visits[uid]["reward"][key].astype(bool)
                    orig_hit = truth[key]
                    assert not np.any(hit & ~fresh[key])
                    count[n // 3 - 1] += np.array(
                        [
                            length,
                            length - int(t == 0),
                            seen[key].sum(),
                            fresh[key].sum(),
                            orig_hit.sum(),
                            hit.sum(),
                            np.sum(orig_hit & hit),
                            np.sum(ask[key] != orig[key]),
                            np.sum(~hit & fresh[key]),
                        ],
                        dtype=np.int64,
                    )
                    tick += length
            current = {uid for _, uid in teacher.cur} | {r[1] for h in teacher.hist for r in h}
            teacher.visits = {u: v for u, v in teacher.visits.items() if u in current}
            if u in (2500, 5000, 10000):
                st = get(u // 2500)["streams"]
                now = teacher.state()
                assert set(st) == set(now)
                for k in st:
                    if k == "visits":
                        assert st[k].keys() == now[k].keys()
                        for uid, visit in st[k].items():
                            for z, r in visit.items():
                                np.testing.assert_array_equal(r, now[k][uid][z])
                    elif k == "hist":
                        # The gaze can be overwritten by a published eye.
                        assert [[r[:3] for r in s] for s in st[k]] == [[r[:3] for r in s] for s in now[k]]
                    else:
                        assert st[k] == now[k], k
                assert count[:, 0].sum() == u * 16 * 64
                out[str(u)] = dict(
                    zip(("small", "large", "all"), [dict(zip(names, k)) for k in (*count, count.sum(0))])
                )
                print(u, round(time.monotonic() - tic, 2), count, flush=True)
                (H / "exposure.json").write_text(
                    json.dumps(out, default=lambda v: v.tolist(), indent=1) + "\n"
                )
    assert not torch.cuda.is_initialized()


if __name__ == "__main__":
    main()
