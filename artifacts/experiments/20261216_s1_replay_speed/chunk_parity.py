"""The promoted route against the pre-promotion route on chunked calls (L > 1, the training and context-pass form), with
real positions: AP1 world 1's place memory, DEV episodes' recorded positions (s_pos), chunks of 64 frames over a growing
sighting history, random invalid frames (masked to -1 in the history as PlaceRun does) and an episode change per lane.
Every call is asserted identical (support and every field of the aligned reads).

Run on a free GPU:  .venv/bin/python -m artifacts.experiments.20261216_s1_replay_speed.chunk_parity
"""

import importlib
import json

import numpy as np
import torch

from saccade import model as M, train as T
from saccade.eval import s1 as S1

FR = importlib.import_module("artifacts.experiments.20261216_s1_replay_speed.fast_route")
OUT = T.ROOT / "artifacts/experiments/20261216_s1_replay_speed/run"
B, L, CHUNKS = 16, 64, 12


def main():
    ck = torch.load(T.ROOT / "artifacts/saccade_ap1/p1_world1/ckpt_10.pt", weights_only=False, map_location="cpu", mmap=True)
    model = M.M0(ck["cfg"]).to(S1.DEV)
    model.load_state_dict(ck["model"])
    mem = model.denoiser.place
    Ldv = dict(np.load(S1.LABELS / "s0_dev_labels.npz"))
    starts = np.r_[0, np.cumsum(Ldv["ep_T"] + 1)][:-1]
    rng = np.random.default_rng(1216)
    long = np.flatnonzero(Ldv["ep_T"] > L * CHUNKS)
    lanes = rng.choice(long, 2 * B, replace=False)
    n = L * CHUNKS
    pos, uid, ts = (np.zeros((B, n, 2), np.int64), np.zeros((B, n), np.int64), np.zeros((B, n), np.int64))
    for b in range(B):                                       # an episode change half way through each lane
        for half, e in enumerate(lanes[2 * b:2 * b + 2]):
            sl = slice(half * n // 2, (half + 1) * n // 2)
            pos[b, sl] = Ldv["s_pos"][starts[e]:starts[e] + n // 2]
            uid[b, sl] = 1000 + e
            ts[b, sl] = np.arange(n // 2)
    valid = rng.random((B, n)) > 0.05
    dev = S1.DEV
    pos, uid, ts, valid = (torch.as_tensor(x, device=dev) for x in (pos, uid, ts, valid))
    rows, calls, aligned = [], 0, 0
    for c in range(CHUNKS):
        sl = slice(c * L, (c + 1) * L)
        hist = torch.cat([uid[:, :c * L, None], ts[:, :c * L, None], pos[:, :c * L]], -1).masked_fill(~valid[:, :c * L, None], -1)
        new = torch.cat([uid[:, sl, None], ts[:, sl, None], pos[:, sl]], -1).masked_fill(~valid[:, sl, None], -1)
        seen = torch.cat([hist, new], 1)
        got = M.PlaceMemory.route(mem, seen, uid[:, sl], ts[:, sl], pos[:, sl], valid[:, sl])
        ref = FR.reference_route(mem, seen, uid[:, sl], ts[:, sl], pos[:, sl], valid[:, sl])
        if not (FR.same(got[0], ref[0]) and FR.same(got[1], ref[1])):
            raise AssertionError(f"chunk {c}: route mismatch")
        calls += 1
        aligned += 0 if got[1] is None else len(got[1].lane)
        rows.append({"chunk": c, "supported": int(got[0].sum()), "aligned_rows": 0 if got[1] is None else len(got[1].lane)})
    res = {"calls": calls, "aligned_rows_total": aligned, "lanes": B, "frames_per_chunk": L, "identical": True, "per_chunk": rows}
    (OUT / "chunk_parity.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "per_chunk"}), flush=True)


if __name__ == "__main__":
    main()
