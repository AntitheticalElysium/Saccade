"""Which of the sharp looks in training could actually cover an animal?

No model and no device. Match the entire random schedule, including
draws that are consumed and then overwritten by a qualified agent.
"""

import os, sys
from pathlib import Path
import numpy as np
import json
import time
from readings import RUNS, TRACE, read
from forecast import ROOT, D

R = Path("/tmp") / ("shared-attention-" + str(os.getuid()))
assert not R.is_symlink()
R.mkdir(mode=0o700, exist_ok=True)
assert R.stat().st_uid == os.getuid()
STEP = 2_560_000
LIVES = 4096
BIT = np.left_shift(np.uint64(1), np.arange(49, dtype=np.uint64))
# 49 possible upper left corners on a 9x9 field.
MASK = np.zeros(64, dtype=np.uint64)
for i in range(49):
    for dy in range(3):
        for dx in range(3):
            j = 9 * (i // 7 + dy) + i % 7 + dx
            if j < 63:
                MASK[j] |= BIT[i]
assert np.bitwise_count(MASK[31]) == 9 and np.bitwise_count(MASK[0]) == 1 and MASK[-1] == 0


def series(path):
    with np.load(path) as z:
        length = z["ep_T"] + 1
        first = np.r_[0, np.cumsum(length)[:-1]]
        loc = z["s_pos"]
        assert len(loc) == length.sum()
        meta = dict(zip(zip(z["ep_shard"], z["ep_slot"]), zip(first, length)))
        out = np.zeros((len(loc), 4), dtype=np.uint64)
        for j, name in enumerate(("zombies", "skeletons", "arrows", "cows")):
            xy = z["s_" + name + "_p"]
            flags = z["s_" + name + "_m"]
            for a in range(0, len(loc), 50000):
                s = slice(a, a + 50000)
                iy, ix = np.moveaxis(xy[s].astype(np.int32) - loc[s, None] + [3, 4], -1, 0)
                ok = flags[s] & (iy >= 0) & (iy < 7) & (ix >= 0) & (ix < 9)
                out[s, j] = np.bitwise_or.reduce(MASK[np.where(ok, 9 * iy + ix, 63)], axis=1)
        filt = z["s_sleep"].astype(np.uint8) + 2 * (z["s_light"] < 0.5).astype(np.uint8)
    return meta, out, filt


def prepare():
    # Build a small reusable index. The original data loader supplies the
    # ordering and tokens. A hash guards every subsequent reconstruction.
    sys.path.insert(0, str(D / "arm/craftax"))
    from saccade import data as data, train as tr, model as m
    import torch

    assert not torch.cuda.is_initialized()
    cfg = tr.load_cfg()
    assert data.LIVES == LIVES and cfg["data"]["streams"] == 16
    assert np.array_equal(m.CENTRES.numpy(), np.array([(j // 7 + 1, j % 7 + 1) for j in range(49)]))
    for j, v in enumerate(m.WINDOWS.numpy()):
        np.testing.assert_array_equal(np.flatnonzero(MASK[:63] & BIT[j]), v[v < 63])
    eps = data.load_split(cfg)["train"]
    streams = data.Streams(eps, 16, 8, 1, cfg["memory"]["sensor"], cfg["data"]["corpora"])
    segments = np.array([e.T + 1 for e in eps], dtype=np.int32)
    base = np.r_[0, np.cumsum(segments)[:-1]]
    meta = {(e.store, e.shard, e.slot): i for i, e in enumerate(eps)}
    assert len(meta) == len(eps)
    assets = R / "entities"
    assets.mkdir(exist_ok=True)
    labels = np.lib.format.open_memmap(
        assets / "masks.npy", mode="w+", dtype=np.uint64, shape=(int(segments.sum()), 4)
    )
    filt = np.lib.format.open_memmap(
        assets / "conditions.npy", mode="w+", dtype=np.uint8, shape=(int(segments.sum()),)
    )
    seen = np.zeros(len(eps), bool)
    for body in cfg["data"]["corpora"]:
        store = body["store"]
        shards = np.unique([e.shard for e in eps if e.store == store])
        paths = (
            [ROOT / store / "labels" / f"batch-{i:06d}.npz" for i in shards]
            if any(e.world for e in eps if e.store == store)
            else [ROOT / "artifacts/eda/s0/s0_train_labels.npz"]
        )
        for p in paths:
            rows, h, mode = series(p)
            for (sh, slot), (start, n) in rows.items():
                i = meta.get((store, sh, slot))
                if i is None:
                    continue
                assert segments[i] == n and not seen[i]
                seen[i] = True
                labels[base[i] : base[i] + n] = h[start : start + n]
                filt[base[i] : base[i] + n] = mode[start : start + n]
            del rows, h, mode
        print(store, seen.sum(), flush=True)
    assert seen.all()
    labels.flush()
    filt.flush()
    initial = streams.state()
    recipe = dict(
        pools=streams.pools,
        pool=streams.pool,
        lengths=segments.tolist(),
        initial=dict(uid=initial["uid"], cur=initial["cur"], rng=initial["rng"], queue=initial["queue"]),
        life=[e.life for e in eps],
        total=len(eps),
    )
    (assets / "recipe.json").write_text(json.dumps(recipe, default=lambda a: a.tolist()))
    print("ready", len(eps), int(segments.sum()), flush=True)


def layout(recipe, end):
    # Exactly the same random calls as Streams, grouped only until the
    # next queue operation. The complete uniform portion is a hard check.
    pools = recipe["pools"]
    pool = recipe["pool"]
    life = recipe["life"]
    lengths = np.asarray(recipe["lengths"])
    base = np.r_[0, np.cumsum(lengths)[:-1]]
    start = recipe["initial"]
    uid = start["uid"]
    queue = [q.copy() for q in start["queue"]]
    rng = np.random.default_rng()
    rng.bit_generator.state = start["rng"]
    active = [list(x) + [0, 0] for x in start["cur"]]
    for phase in range(1, end + 1):
        s = 64 if phase <= 5 else 256
        j = 0
        idx = np.empty(STEP, dtype=np.int32)
        episode = np.empty(STEP, dtype=np.int64)
        stamp = np.empty(STEP, dtype=np.int32)
        toss = np.empty(STEP, dtype=np.uint8)
        for _ in range(STEP // (16 * s)):
            for h, k in enumerate(pool):
                left = s
                w, current, l, t = active[h]
                while left:
                    episodes = pools[k][w]
                    ep = episodes[l]
                    assert life[ep] == l
                    n = int(min(left, lengths[ep] - t))
                    a = slice(j, j + n)
                    stamp[a] = np.arange(t, t + n)
                    idx[a] = base[ep] + stamp[a]
                    episode[a] = current * LIVES + l
                    z = rng.integers(1, 8, size=(n, 2)) - 1
                    toss[a] = z[:, 0] * 7 + z[:, 1]
                    t += n
                    j += n
                    left -= n
                    if t == lengths[ep]:
                        t = 0
                        l += 1
                        if l == len(episodes):
                            l = 0
                            if not queue[k]:
                                queue[k] = rng.permutation(len(pools[k])).tolist()
                            w = queue[k].pop()
                            uid += 1
                            current = uid
                active[h] = (w, current, l, t)
        assert j == STEP
        yield phase, idx, episode, stamp, toss


def cohort(window, masks):
    present = masks != 0
    g = window[present]
    v = masks[present]
    n = len(v)
    if n == 0:
        return dict(n=0)
    count = np.bincount(g, minlength=49)
    actual = int(np.count_nonzero(v & BIT[g]))
    opportunities = np.array([np.count_nonzero(v & code) for code in BIT])
    np.testing.assert_equal(opportunities.sum(), np.bitwise_count(v).sum())
    return dict(
        n=n,
        hits=actual,
        rate=actual / n,
        exact_uniform=opportunities.mean() / n,
        same_centers=float((opportunities / n) @ (count / n)),
        profile=count.tolist(),
    )


def targets(idx, h, f):
    seen = h[idx]
    flags = f[idx]
    awake = (flags & 1) == 0
    dim = (flags & 2) > 0
    z, s, a, c = seen.T
    return dict(
        zombie=z * awake,
        arrow=a * awake,
        skeleton=s * awake,
        cow=c * awake,
        threat=(z | s | a) * awake,
        zombie_dim=z * (awake & dim),
        zombie_bright=z * (awake & ~dim),
    )


def run(roles, end):
    folder = R / "entities"
    recipe = json.loads((folder / "recipe.json").read_text())
    h, f = [np.load(folder / k, mmap_mode="r") for k in ("masks.npy", "conditions.npy")]
    tr = {}
    for role in roles:
        where = RUNS[role]
        lines = read(where / "predictive_gaze.jsonl")
        chunk = np.asarray(
            [(v["chunk_frames"], v["learned_fraction"], v["served_version"]) for v in lines if "chunk_frames" in v]
        )
        ages = np.cumsum(chunk[:, 0]).astype("int64")
        n = min(end, int(ages[-1] // STEP))
        tr[role] = (
            np.memmap(where / "predictive_gaze.bin", dtype=TRACE, mode="r", shape=(int(n * STEP),)),
            chunk,
            ages,
            n,
        )
    start = time.monotonic()
    for step, ids, ep, stamp, toss in layout(recipe, end):
        todo = []
        for role, (tape, chunk, ages, n) in tr.items():
            if step > n:
                continue
            part = tape[(step - 1) * STEP : step * STEP]
            ages_on = (ages > STEP * (step - 1)) & (ages <= STEP * step)
            assert np.sum(chunk[ages_on, 0]) == STEP
            mean = float(np.average(chunk[ages_on, 1], weights=chunk[ages_on, 0]))
            serving = np.unique(chunk[ages_on, 2]).astype(int).tolist()
            np.testing.assert_array_equal(ep, part["episode"])
            np.testing.assert_array_equal(stamp, part["time"])
            window = part["window"]
            if mean == 0:
                np.testing.assert_array_equal(toss, window)
            initial = stamp == 0
            assert np.allclose(part["probability"][initial], 1 / 49, atol=1e-6)
            path = D / f"attention_{role}_{step}.json"
            if path.exists():
                continue
            todo.append((role, path, window, mean, serving))
        if not todo:
            continue
        tests = targets(ids, h, f)
        for role, path, window, mean, serving in todo:
            fractions = np.bincount(window, minlength=49) / STEP
            out = dict(
                role=role,
                phase=step,
                frames=STEP,
                share=mean,
                serving=serving,
                frequencies=fractions.reshape(7, 7),
                hud=float(fractions[35:].sum()),
                starts=int((stamp == 0).sum()),
                windows={k: cohort(window, mask) for k, mask in tests.items()},
            )
            print(
                role,
                step,
                round(mean, 2),
                round(out["hud"], 4),
                *[np.round(list(out["windows"][k].values())[2:5], 4) for k in ("zombie", "threat", "arrow")],
                round(time.monotonic() - start, 1),
                flush=True,
            )
            path.write_text(json.dumps(out, indent=1, allow_nan=False, default=lambda x: x.tolist()) + "\n")


if __name__ == "__main__":
    if sys.argv[1] == "prepare":
        prepare()
    else:
        run(sys.argv[1].split(","), int(sys.argv[2]))
