"""Trace possible cache hits against every actual AP1 training sample. No model changes."""

import json
import numpy as np
import torch
from saccade import data as D
from saccade.predictive_eye import TRACE
from fresh import ROOT, P


def run():
    prev = {}
    data = P.parent / "saccade_ap1/p1_world1"
    cfg = torch.load(data / "ckpt_10.pt", weights_only=False, map_location="cpu", mmap=True)["cfg"]
    ep = D.load_split(cfg)["train"]
    streams = D.Streams(ep, 16, 8, seed=1)
    trace = np.memmap(data / "predictive_gaze.bin", dtype=TRACE, mode="r")
    offsets = D.frame_offsets(ep)
    n = offsets[-1]
    last = np.full(n, -1, np.int32)
    looks = np.full(n, -1, np.int16)
    age = np.zeros(15626, np.int64)
    ago = np.zeros(200001, np.int64)
    report = []
    i = 0
    frame = np.zeros(15626, int)
    for step in range(15625):
        size = 64 if step < 12500 else 256
        tape = trace[i : i + 16 * size].reshape(16, size)
        frame[step] = i
        if step in [0, 12500]:
            hit = match = overlap = after = total = 0
        for lane in range(16):
            j = 0
            while j < size:
                (e, uid), t = streams.cur[lane], streams.t[lane]
                count = min(size - j, ep[e].T + 1 - t)
                D.fixation_prior(streams.rng, (count,))
                part = tape[lane, j : j + count]
                assert (part["episode"] == uid).all() and np.array_equal(part["time"], np.arange(t, t + count))
                if t + count > 1:
                    cut = int(t == 0)
                    k = offsets[e] + t + cut - 1
                    length = count - cut
                    sl = slice(k, k + length)
                    v = last[sl]
                    valid = (v >= 0) & (v < step)
                    delta = step - v[valid]
                    np.add.at(age, delta, 1)
                    np.add.at(ago, (i - frame[v[valid]]) // 256, 1)
                    xy = looks[sl]
                    # observed gaze on the immediate predecessor, including chunk boundaries
                    ids = np.arange(i + lane * size + j + cut, i + lane * size + j + count) - 1
                    if j == 0 and not cut:
                        ids[0] = (
                            i
                            - (16 - lane) * (64 if step <= 12500 else 256)
                            + (64 if step <= 12500 else 256)
                            - 1
                        )
                    assert (trace["episode"][ids] == uid).all()
                    real = trace["window"][ids].astype(int)
                    match += int((valid & (xy == real)).sum())
                    overlap += int(
                        (valid & (abs(xy // 7 - real // 7) < 3) & (abs(xy % 7 - real % 7) < 3)).sum()
                    )
                    hit += int(valid.sum())
                    total += length
                    after += int((valid & (v >= 12500)).sum())
                # do not overwrite current episode until the entire stream chunk has been read
                dest = slice(offsets[e] + t, offsets[e] + t + count)
                # hold the last predecessor until the start of its next chunk has queried it
                if t:
                    last[offsets[e] + t - 1] = prev[lane][0]
                    looks[offsets[e] + t - 1] = prev[lane][1]
                delay = int(t + count <= ep[e].T)
                sl = slice(dest.start, dest.stop - delay)
                last[sl] = step
                looks[sl] = part["window"][: count - delay]
                if delay:
                    prev[lane] = step, int(part["window"][-1])
                j += count
                streams.t[lane] += count
                if streams.t[lane] > ep[e].T:
                    streams.cur[lane], streams.t[lane] = streams._pull(), 0
        i += size * 16
        if step in [12499, 15624]:

            def quant(hist):
                return np.searchsorted(hist.cumsum(), hist.sum() * np.array([0.1, 0.5, 0.9])).tolist()

            report.append(
                dict(
                    size=size,
                    transitions=total,
                    hits=hit,
                    same_window=match,
                    overlap=overlap,
                    late_cache=after,
                    age_updates=quant(age),
                    age_frames=(np.array(quant(ago)) * 256).tolist(),
                    by_age={k: int(age[: k + 1].sum()) for k in (50, 100, 250, 500, 1000, 2000)},
                )
            )
            age.fill(0)
            ago.fill(0)
    assert i == len(trace)
    result = dict(
        episodes=len(ep), frames=int(n), tape=i, bytes_per_frame=2 * (81 * 16 + 9 * 64 + 8), schedule=report
    )
    print(result)
    (ROOT / "sword.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    run()
