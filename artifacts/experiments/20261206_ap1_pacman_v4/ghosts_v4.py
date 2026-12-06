"""The display's ghost reader refitted for a v4 checkpoint (PLAN.md, Judging: the named-ghost guard). This is the 12-05
fit (20261205_remake_display/ghosts.py: same games, cached pixel labels, network, steps, calibration and scoring).
Only the tokens change: every frame of those v2-corpus games encoded by the checkpoint's own encoder, where the 12-05
fit read v2's cached tokens. The ghost heads and thresholds are added to the bundle readers_v4.py wrote.
PYTHONPATH=. JAX_PLATFORMS=cpu .venv/bin/python -m artifacts.experiments.20261206_ap1_pacman_v4.ghosts_v4 CKPT BUNDLE"""
import importlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

from saccade import data as D, model as M, train as T

G = importlib.import_module("artifacts.experiments.20261205_remake_display.ghosts")


def fit(p, target, steps=6000, batch=256, seed=1205):
    """G.fit on the GPU (same seed, steps, batches, optimiser and schedule); the network is returned on the CPU."""
    torch.manual_seed(seed)
    net = G.GhostReader().cuda()
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=steps)
    rng = np.random.default_rng(seed)
    p, target = p.cuda(), tuple(t.cuda() for t in target)
    for step in range(steps):
        i = torch.from_numpy(rng.integers(len(p), size=batch)).cuda()
        l = G.loss(net, p[i].float(), *(t[i] for t in target))
        opt.zero_grad(), l.backward(), opt.step(), sched.step()
        if step % 500 == 0:
            print(f"step {step} loss {l.item():.4f}", flush=True)
    return net.cpu().eval()


@torch.no_grad()
def tokens(encoder, episodes, ids):
    out = []
    for i in ids:
        ep = episodes[i]
        for a in range(0, ep.T + 1, 256):
            frames = torch.from_numpy(D.frames_of(ep, a, min(a + 255, ep.T))).cuda()
            out.append(encoder.periphery(frames)[0].half().cpu())
    return torch.cat(out)


def main():
    ckpt, bundle = Path(sys.argv[1]), Path(sys.argv[2])
    torch.set_num_threads(6)
    source = torch.load(ckpt, map_location="cpu", weights_only=False, mmap=True)
    encoder = M.Perception(source["cfg"]).cuda().eval()
    encoder.load_state_dict({k.removeprefix("perception."): v for k, v in source["model"].items() if k.startswith("perception.")})
    split = D.load_split(G.CFG)
    with np.load(G.ARCHIVE / "tokens_train.npz") as z:
        n_train = len(z["offsets"]) - 1
    with np.load(G.ARCHIVE / "tokens_dev.npz") as z:
        n_dev = len(z["offsets"]) - 1
    train_eps = np.arange(n_train)
    cal_eps, fit_eps = train_eps[train_eps % 5 == 0], train_eps[train_eps % 5 != 0]
    dev_eps = np.sort(np.random.default_rng(1205).choice(n_dev, 40, replace=False))
    data = {}
    for name, sp, eps in (("fit", "train", fit_eps), ("cal", "train", cal_eps), ("dev", "dev", dev_eps)):
        named, scared = G.labels(sp, name, eps)                          # the 12-05 cached pixel labels
        p = tokens(encoder, split[sp], eps)
        assert len(p) == len(named), (name, len(p), len(named))
        data[name] = (p, named, scared)
        print(name, len(p), "frames", flush=True)
    net = fit(data["fit"][0], G.targets(*data["fit"][1:]))
    named_th, fright_th = G.calibrate(G.predict(net, data["cal"][0]), *data["cal"][1:])
    report = {"world_sha256": T.file_sha256(ckpt), "thresholds": {"named": named_th.tolist(), "frightened": fright_th}}
    for name in ("cal", "dev"):
        xy, fright = G.read(G.predict(net, data[name][0]), named_th, fright_th)
        report[name] = G.score(xy, fright, *data[name][1:])
    saved = torch.load(bundle, map_location="cpu", weights_only=True)
    assert saved["world_sha256"] == report["world_sha256"], "the bundle belongs to another checkpoint"
    saved.update(ghosts=net.state_dict(), ghost_thresholds=torch.cat([named_th, torch.tensor([fright_th])]))
    torch.save(saved, bundle)
    bundle.with_name(bundle.stem + "_ghosts.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1), flush=True)


if __name__ == "__main__":
    main()
