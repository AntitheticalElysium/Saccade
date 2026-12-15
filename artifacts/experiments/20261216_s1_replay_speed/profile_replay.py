"""Where does S1's replay spend its time, and how does it scale with lanes (episodes advanced together)?

Drives the canonical saccade/eval replay unchanged (smoke-mode Evaluation, so the panel checks accept a DEV subset)
on the first N DEV episodes of AP1 world 1's selected checkpoint, at the full run's density of tests per frame
(30,000 draws over 304,898 DEV frames; controls on the same 13.8% share). Tests are drawn at t < HORIZON so every
configuration replays the same frames.

1. lanes 32 / 64 / 128: wall seconds per replayed step and per test, peak GPU memory;
2. cProfile of one 32-lane group (Python-side attribution, including blocking device syncs);
3. torch.profiler over 40 steps: CUDA kernels launched per step and device-busy share.

Run after S1 finishes (needs the GPU):  .venv/bin/python -m artifacts.experiments.20261216_s1_replay_speed.profile_replay
"""

import os

os.environ.setdefault("MAMBA_DETERMINISTIC", "1")
os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import cProfile
import io
import json
import pstats
import time
from pathlib import Path

import numpy as np
import torch

from saccade import model as M, train as T
from saccade.eval import ap1, ap1_replay as R, s1 as S1

HERE = Path(__file__).parent
OUT = HERE / "run"
CKPT = T.ROOT / "artifacts/saccade_ap1/p1_world1/ckpt_10.pt"
N_DEV, N_TRAIN, HORIZON = 128, 10, 300
FULL_DRAWS, FULL_FRAMES, FULL_CONTROL_SHARE = 30000, 304898, (4096 + 65) / 30065


def setup():
    ck = torch.load(CKPT, weights_only=False, map_location="cpu", mmap=True)
    cfg = ck["cfg"]
    ev = ap1.Evaluation(ck, OUT / "unused", True, S1.DEV)
    model = M.M0(cfg).to(S1.DEV)
    model.load_state_dict(ck["model"])
    model.eval()
    torch.manual_seed(ck["world_seed"])
    untrained = M.M0(cfg).perception.to(S1.DEV).eval()
    del ck
    Ltr = S1.first_episodes(dict(np.load(S1.LABELS / "s0_train400_labels.npz")), N_TRAIN)
    Ldv = S1.first_episodes(dict(np.load(S1.LABELS / "s0_dev_labels.npz")), N_DEV)
    t = time.monotonic()
    _, enc_dv = ev.encode(model, Ltr, Ldv, untrained)
    return ev, model, Ldv, enc_dv, time.monotonic() - t


def draws(Ldv, enc_dv, seed=0):
    rng = np.random.default_rng(seed)
    T_ = np.minimum(Ldv["ep_T"], HORIZON)
    n = int(round(FULL_DRAWS * T_.sum() / FULL_FRAMES))
    ep = rng.choice(len(enc_dv), n, p=T_ / T_.sum())
    ts = np.array([rng.integers(1, min(len(enc_dv[e]["p"]), HORIZON)) for e in ep])
    return ep, ts, int(round(n * FULL_CONTROL_SHARE))


def with_lanes(n):
    R.groups = lambda lengths, lanes=32, limit=4096: ap1.groups(lengths, lanes=n, limit=limit)


_panel = R.fork_panel
LIMIT = [HORIZON]


def bounded_panel(L, smoke):
    """The canonical engine panel restricted to roots before the current limit, so every run replays the same frames."""
    schedule, facts, roots = _panel(L, smoke)
    return {k: v for k, v in schedule.items() if k[1] < LIMIT[0]}, facts, roots


R.fork_panel = bounded_panel


def horizons_of(Ldv, n, ep, ts):
    h = np.zeros(n, int)
    np.maximum.at(h, ep, ts)
    for e, t in bounded_panel(Ldv, True)[0]:
        h[e] = max(h[e], t)
    return h


def timed(ev, model, Ldv, enc, ep, ts, nc):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t = time.monotonic()
    R.replay(ev, model, enc, Ldv, ep, ts, control_count=nc)
    torch.cuda.synchronize()
    return time.monotonic() - t, torch.cuda.max_memory_allocated() / 2**20


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ev, model, Ldv, enc_dv, enc_s = setup()
    ep, ts, nc = draws(Ldv, enc_dv)
    res = {"checkpoint": str(CKPT), "dev_episodes": N_DEV, "horizon": HORIZON, "tests": len(ep), "controls": nc,
           "encode_seconds": enc_s, "lanes": {}}
    horizons = horizons_of(Ldv, len(enc_dv), ep, ts)
    res["forks"] = len(bounded_panel(Ldv, True)[0])
    prior = OUT / "profile.json"
    if prior.exists():                                   # keep earlier lane timings when only re-profiling
        res["lanes"] = json.loads(prior.read_text()).get("lanes", {})
    for lanes in [int(x) for x in os.environ.get("LANES", "32,64,128").split(",") if x]:
        with_lanes(lanes)
        steps = sum(int(horizons[g].max()) + 1 for g in ap1.groups(horizons + 1, lanes=lanes, limit=2**30))
        try:
            wall, peak = timed(ev, model, Ldv, enc_dv, ep, ts, nc)
        except torch.OutOfMemoryError as e:
            res["lanes"][lanes] = {"steps": steps, "error": "CUDA out of memory: " + str(e)[:160]}
            torch.cuda.empty_cache()
            continue
        res["lanes"][lanes] = {"steps": steps, "wall_s": wall, "s_per_step": wall / steps, "s_per_test": wall / len(ep),
                               "peak_gpu_mib": peak}
        print(lanes, res["lanes"][lanes], flush=True)
    # 2. cProfile, one 32-lane group
    with_lanes(32)
    sub = np.isin(ep, np.argsort(-horizons, kind="stable")[:32])
    prof = cProfile.Profile()
    prof.enable()
    timed(ev, model, Ldv, enc_dv, ep[sub], ts[sub], int(round(sub.sum() * FULL_CONTROL_SHARE)))
    prof.disable()
    s = io.StringIO()
    pstats.Stats(prof, stream=s).sort_stats("cumulative").print_stats(45)
    (OUT / "cprofile_cumulative.txt").write_text(s.getvalue())
    s = io.StringIO()
    pstats.Stats(prof, stream=s).sort_stats("tottime").print_stats(45)
    (OUT / "cprofile_tottime.txt").write_text(s.getvalue())
    # 3. torch.profiler, 40 steps of one group
    keep = sub & (ts < 40)
    LIMIT[0] = 40
    from torch.profiler import profile, ProfilerActivity
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as p:
        wall, _ = timed(ev, model, Ldv, enc_dv, ep[keep], ts[keep], int(keep.sum()))
    ka = [e for e in p.key_averages() if e.device_type == torch.autograd.DeviceType.CUDA]
    kernels = sum(e.count for e in ka)
    busy = sum(e.self_device_time_total for e in ka) / 1e6
    res["torch_profiler"] = {"steps": 40, "wall_s": wall, "cuda_kernels": kernels, "kernels_per_step": kernels / 40,
                             "device_busy_s": busy, "device_busy_share": busy / wall}
    (OUT / "torch_profiler_top.txt").write_text(
        p.key_averages().table(sort_by="self_cuda_time_total", row_limit=40, max_name_column_width=70))
    (OUT / "profile.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1), flush=True)


if __name__ == "__main__":
    main()
