"""Parity and speed of the streaming route (fast_route.py) inside the canonical S1 replay.

1. parity, first 64 DEV episodes, 32 lanes: the canonical replay, then the replay with the streaming route checked
   against the canonical one on every call (identical support and aligned reads), then the replay outputs compared
   (generated frames, controls, forks) bit for bit;
2. speed, the profile's 128 episodes: 32 and 64 lanes with the streaming route (canonical: run/profile.json).

Run on a free GPU:  .venv/bin/python -m artifacts.experiments.20261216_s1_replay_speed.parity
"""

import importlib
import json
import time

import numpy as np
import torch

P = importlib.import_module("artifacts.experiments.20261216_s1_replay_speed.profile_replay")
FR = importlib.import_module("artifacts.experiments.20261216_s1_replay_speed.fast_route")
R = P.R


def equal(a, b, path="out"):
    if isinstance(a, torch.Tensor):
        if not (a.shape == b.shape and torch.equal(a, b)):
            d = (a.float() - b.float()).abs().max().item() if a.shape == b.shape else "shape"
            return [f"{path}: max abs diff {d}"]
        return []
    if isinstance(a, dict):
        return [x for k in a for x in equal(a[k], b[k], f"{path}.{k}")]
    if isinstance(a, (list, tuple)):
        return [x for i, (u, v) in enumerate(zip(a, b)) for x in equal(u, v, f"{path}[{i}]")] + (
            [f"{path}: length {len(a)} vs {len(b)}"] if len(a) != len(b) else [])
    if isinstance(a, np.ndarray):
        return [] if np.array_equal(a, b) else [f"{path}: array differs"]
    return [] if a == b else [f"{path}: {a!r} vs {b!r}"]


def run(ev, model, Ldv, enc, ep, ts, nc):
    torch.cuda.synchronize()
    t = time.monotonic()
    out = R.replay(ev, model, enc, Ldv, ep, ts, control_count=nc)
    torch.cuda.synchronize()
    return out, time.monotonic() - t


def main():
    P.OUT.mkdir(parents=True, exist_ok=True)
    ev, model, Ldv, enc_dv, _ = P.setup()
    ep, ts, nc = P.draws(Ldv, enc_dv)
    res = {"tests": len(ep)}
    # 1. parity on the first 64 episodes
    P.with_lanes(32)
    sub = ep < 64
    args = (ev, model, Ldv, enc_dv, ep[sub], ts[sub], int(round(sub.sum() * P.FULL_CONTROL_SHARE)))
    ref, t_ref = run(*args)
    FR.install(check=True)
    got, t_chk = run(*args)
    FR.uninstall()
    diffs = equal(ref, got)
    res["parity"] = {"episodes": 64, "tests": int(sub.sum()), "route_calls_checked": FR.CALLS["checked"],
                     "canonical_s": t_ref, "checked_s": t_chk, "output_differences": diffs[:20],
                     "bit_identical": not diffs}
    print("parity", res["parity"], flush=True)
    # 2. speed on the profile's 128 episodes
    FR.install(check=False)
    res["lanes"] = {}
    for lanes in (32, 64):
        P.with_lanes(lanes)
        torch.cuda.reset_peak_memory_stats()
        try:
            _, wall = run(ev, model, Ldv, enc_dv, ep, ts, nc)
            res["lanes"][lanes] = {"wall_s": wall, "s_per_test": wall / len(ep),
                                   "peak_gpu_mib": torch.cuda.max_memory_allocated() / 2**20}
        except torch.OutOfMemoryError as e:
            res["lanes"][lanes] = {"error": str(e)[:160]}
            torch.cuda.empty_cache()
        print(lanes, res["lanes"][lanes], flush=True)
    FR.uninstall()
    (P.OUT / "parity.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1), flush=True)


if __name__ == "__main__":
    main()
