"""Independent AP1 integration fixture. Use a trained spatial continuation, with its ancestral published policy, on 32 lanes."""

import json
from importlib import import_module
from pathlib import Path
import time
import numpy as np
import torch
from saccade import model as M, train as T
from saccade.eval import ap1 as A, ap1_metrics as Q, ap1_replay as R, s1 as S

HERE = Path(__file__).resolve().parent
parent = HERE.parent
dev = torch.device("cuda")


def load(path):
    return torch.load(path, map_location="cpu", mmap=True, weights_only=False)


@torch.no_grad()
def main():
    torch.cuda.set_per_process_memory_fraction(0.62)
    cfg = T.load_cfg()
    eye = load(parent / "20261211_orthogonal_place/run/train_ridge_73034_96_16/eye.pt")
    cfg["fixation"]["predictive_eye"] = eye["settings"]
    ev = A.Evaluation(dict(cfg=cfg, fixation_controller=eye), HERE / "run/tmp.json", True, dev)
    w = parent / "20261214_spatial_motion/run/73034_spatial/world_280.pt"
    m = M.M0(cfg).to(dev).eval()
    m.load_state_dict(load(w))
    source = "canonical"
    if cfg["denoiser"]["positions"]["temporal"] == "rope_1d":
        import_module("artifacts.experiments.20261214_spatial_motion.world").apply_rotations(m.denoiser)
        source = "experimental"
    print("spatial branch", source, flush=True)
    ev.eye = ev.rollout(m)
    # Exclude short games so no padding in this fixed-width stress case. Keep only the first 96 observations.
    L = dict(np.load(S.LABELS / "s0_dev_labels.npz"))
    ids = np.flatnonzero(L["ep_T"] >= 95)[:32]
    s = np.r_[0, np.cumsum(L["ep_T"] + 1)]
    t = np.r_[0, np.cumsum(L["ep_T"])]
    for k, v in L.items():
        if k.startswith("ep_"):
            L[k] = v[ids]
        else:
            index, n = (s, 96) if k.startswith("s_") else (t, 95)
            L[k] = v[(index[ids, None] + np.arange(n)).ravel()]
    L["ep_T"][:] = 95
    tic = time.monotonic()
    tape = ev.acquire(m, L, 4173901)
    enc = S.encode(m, L, cfg, ap1=tape, retain=False)
    print("acquired and encoded", time.monotonic() - tic, flush=True)
    ep = np.repeat(np.arange(32), 12)
    ts = np.tile(np.array([1, 5, 8, 10, 12, 18, 24, 32, 60, 63, 76, 95]), 32)
    orig = R.fork_panel

    def filtered(labels, smoke):
        full = dict(labels, ep_T=np.full(32, 2500))
        schedule, facts, roots = orig(full, smoke)
        return {k: v for k, v in schedule.items() if k[1] <= 95}, facts, roots

    R.fork_panel = filtered
    t0 = time.monotonic()
    try:
        gen, side, forks = R.replay(ev, m, enc, L, ep, ts)
    finally:
        R.fork_panel = orig
    replay = time.monotonic() - t0
    target = torch.stack([enc[e]["p"][j] for e, j in zip(ep, ts)]).float()
    prev = torch.stack([enc[e]["p"][j - 1] for e, j in zip(ep, ts)]).float()
    delta = torch.stack([enc[e]["pos"][j] - enc[e]["pos"][j - 1] for e, j in zip(ep, ts)]).numpy()
    action = np.array([int(enc[e]["prev_action"][j]) for e, j in zip(ep, ts)])
    _, masks = Q.panels(L, ep, ts)

    def loss(p):
        return (p[:, :63].float() - target[:, :63]).square().mean(-1).cpu().numpy()

    by = {}
    for name in ("archive", "unseen", "recent"):
        by[name] = {a: Q.measure(loss(gen["p"]), masks[name], ep, loss(z["p"])) for a, z in side.items()}
    info = dict(
        temporal=source,
        world=T.file_sha256(w),
        eye=ev.identity["eye"],
        lanes=32,
        steps=96,
        targets=len(ts),
        replay_seconds=replay,
        total_seconds=time.monotonic() - tic,
        peak=torch.cuda.max_memory_allocated(),
        engine_roots=len(forks[0]),
        map_mse=by,
        movement=Q.movement_report(
            ep, action, delta, prev, dict(real=target, sensed=gen["p"], held=side["held"]["p"])
        ),
    )
    assert all(torch.isfinite(v).all() for v in gen.values())
    assert all((gen["p"] != v["p"]).any() for v in side.values())
    assert torch.equal(gen["p"][ts == 1], side["prior"]["p"][ts == 1])
    (HERE / f"spatial_{source}.json").write_text(json.dumps(info, indent=1, allow_nan=False) + "\n")
    print(info["replay_seconds"], by["archive"]["prior"])


if __name__ == "__main__":
    main()
