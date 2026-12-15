"""Fixed query, actual sensed motion, four physical calls. Only the denoiser's record read changes."""

from pathlib import Path
from importlib import import_module
from types import SimpleNamespace
from unittest.mock import patch
import time
import json
import sys

import torch
import numpy as np
from saccade import model as M, train as T, data as D

fit = import_module("artifacts.experiments.20261214_shared_motion_variable.fit")
prev = import_module("artifacts.experiments.20261214_spatial_motion.world")
config = import_module("artifacts.experiments.20261214_shared_motion_variable.reproduce")
here = Path(__file__).parent
follow = "--separate" in sys.argv
names = (
    ("original", "shift_once", "transport", "zero")
    if not follow
    else ("original", "overlap_only", "clear_only", "last_observed")
)
prefix = "separate_" if follow else ""
seeds = (73034, 94673)


def route(den, step):
    loc = den.place.location
    cells = loc.world.nonzero().flatten()
    theta = loc.phase(step)
    sim = (loc.sightings(theta) @ loc.sightings(torch.zeros_like(theta)).transpose(-2, -1)) / len(loc.W)
    value, index = sim.max(-1)
    valid = value > den.place.null
    src = torch.arange(M.N, device=step.device).expand(*step.shape[:-1], -1).clone()
    src[..., cells] = torch.where(valid, cells[index], -1)
    # Geometric audit, never used to construct the correspondence.
    shifted = cells + step[..., 0, None] * 9 + step[..., 1, None]
    legal = (
        (cells % 9 + step[..., 1, None] >= 0)
        & (cells % 9 + step[..., 1, None] < 9)
        & (shifted >= 0)
        & torch.isin(shifted, cells)
    )
    assert torch.equal(valid, legal)
    assert torch.equal(src[..., cells][legal], shifted[legal])
    return src


def remap(trace, src):
    return trace.gather(-2, src.clamp(min=0)[..., None].expand_as(trace)).masked_fill(
        (src < 0)[..., None], 0.0
    )


def traces(model, a):
    p = a["p"]
    den = model.denoiser
    first = torch.zeros(p.shape[:2], dtype=torch.bool, device=p.device)
    pos = a["pos"]
    delta = pos - torch.cat((pos[:, :1], pos[:, :-1]), 1)
    src = route(den, delta)
    s = model.record.zero(len(p), p.device)
    old, _ = model.record.scan(p, first, s)
    once = remap(old, src)
    aligned = []
    unshifted = []
    for i in range(p.shape[1]):
        unshifted.append(s)
        s = remap(s, src[:, i])
        aligned.append(s)
        s = model.record.scan(p[:, i : i + 1], first[:, i : i + 1], s)[1][:, 0]
    sequence = torch.stack(aligned, 1)
    stationary = ~delta.any(-1)
    assert torch.equal(once[stationary], old[stationary])
    for value in (once, sequence):
        assert torch.equal(value[:, :, ~den.place.location.world], old[:, :, ~den.place.location.world])
    with T.autocast(p.device, model.cfg):
        target = (old, once, sequence, torch.zeros_like(old))
        if follow:
            valid = (src >= 0)[..., None]
            target = (
                old,
                torch.where(valid, once, old),
                torch.where(valid, old, 0.0),
                torch.stack(unshifted, 1),
            )
        features = [den.record_read(z) for z in target]
    torch.testing.assert_close(features[0], a["rec"], rtol=0, atol=0)
    return features, delta, src


@torch.no_grad()
def evaluate(seed, kind):
    t0 = time.monotonic()
    cfg = T.load_cfg()
    dev = torch.device("cuda")
    config.configure(4, 2 if seed == 73034 else 4, 1, 1)
    model = M.M0(cfg).to(dev).eval().requires_grad_(False)
    file = prev.folder(seed, kind) / "world_280.pt"
    model.load_state_dict(prev.load(file))
    den = model.denoiser
    if kind == "spatial":
        prev.apply_rotations(den)
    elif cfg["denoiser"]["positions"]["temporal"] != "rope_1d":
        raise ValueError("Use original recipe for the native reference")
    w = SimpleNamespace(m=model, den=den, cfg=cfg, device=dev)
    candidates = [e for e in D.load_split(cfg)["dev"] if e.T >= 40]
    rng = np.random.default_rng(21518)
    episodes = [candidates[i] for i in rng.choice(len(candidates), 96, False)]
    starts = [int(rng.integers(e.T - 38)) for e in episodes]
    errors = []
    masks = []
    ladder, e, d = M.shortcut_ladder(cfg)
    for left in range(0, 96, 4):
        a = fit.contexts(w, episodes[left : left + 4], starts[left : left + 4], 40, 71000 + left)
        feat, delta, src = traces(model, a)
        r, t = torch.where(torch.ones((4, 32), dtype=torch.bool, device=dev))
        t = t + 8
        moved = delta[r, t].any(1)[:, None]
        world = den.place.location.world[None].expand(len(t), -1)
        masks.append(
            torch.stack(
                [
                    world & moved & (src[r, t] >= 0),
                    world & moved & (src[r, t] < 0),
                    world & moved,
                    world & ~moved,
                    (torch.arange(M.N, device=dev) >= 63)[None].expand_as(world),
                    world,
                ],
                -1,
            )
            .cpu()
            .numpy()
        )

        def one(x):
            return x[r, t, None]

        ix = t[:, None] + torch.arange(-den.window, 0, device=dev)
        # Use each original time exactly, avoiding any change to cached spatial rotary phases.
        per_t = []
        for j in range(8, 40):
            idx = (t == j).nonzero().flatten()

            def select(x):
                return torch.cat([one(x)[idx]] * len(names))

            kv = [
                tuple(torch.cat([a[f"{role}{i}"][r[idx, None], ix[idx]]] * len(names)) for role in ("k", "v"))
                for i in (0, 1)
            ]
            reads = M.PlaceReads(den.place, {i: select(a[f"r{i}"]) for i in range(len(den.place.stores))})
            reads.pos = select(a["pos"])
            memory = (select(a["m"]), torch.cat([one(z)[idx] for z in feat]))
            gen = torch.Generator(device=dev).manual_seed(521000 + left * 100 + j)

            def noise(v):
                return torch.cat([torch.randn(v.shape, device=dev, generator=gen)] * len(names))

            p, v = noise(one(a["p"])[idx]), noise(one(a["v"])[idx])
            cmd = select(a["a"])
            fix = select(a["fix"])
            g = torch.zeros(len(cmd), 1, M.G, den.inp[1].in_features, device=dev)
            cache = dict(kv=kv, t=j + 8)
            with T.autocast(dev, cfg), patch.object(den.record_read, "forward", lambda z: z):
                for level, tau in ladder:
                    code = torch.full_like(cmd, M.shortcut_code(level, e, den.k_max))
                    o, _ = den.step((p, g, v), code, cmd, memory, fix, cache, place=reads)
                    p = p + (o[0].float().clamp(-3, 3) - p) / (1 - tau) * d
                    v = v + (o[2].float().clamp(-3, 3) - v) / (1 - tau) * d
            err = (p - select(a["p"]).float()).square().mean(-1).view(len(names), 4, M.N)
            per_t.append(err)
        errors.append(torch.stack(per_t, 2).reshape(len(names), -1, M.N).cpu().numpy())
        if left % 16 == 0:
            print(seed, kind, left, round(time.monotonic() - t0, 1), flush=True)
    path = here / "run" / f"{prefix}{seed}_{kind}.npz"
    if follow:
        source = np.load(here / "run" / f"{seed}_{kind}.npz")
        np.testing.assert_array_equal(np.concatenate(errors, axis=1)[0], source["errors"][0])
        np.testing.assert_array_equal(np.concatenate(masks), source["masks"])
    np.savez_compressed(
        path,
        errors=np.concatenate(errors, 1),
        masks=np.concatenate(masks),
        ep=[e.key for e in episodes],
        starts=starts,
    )
    print(path, round(time.monotonic() - t0, 1), flush=True)


def score():
    from saccade.eval.ap1_metrics import measure

    out = {}
    labels = ["overlap", "entering", "moving_map", "stationary_map", "hud", "all_map"]
    for kind in ("native", "spatial"):
        arms = [np.load(here / "run" / f"{prefix}{seed}_{kind}.npz") for seed in seeds]
        assert all(np.array_equal(arms[0][k], arms[1][k]) for k in ("ep", "starts", "masks"))
        ep = np.tile(np.repeat(arms[0]["ep"], 32), 2)
        errors = np.concatenate([q["errors"] for q in arms], axis=1)
        mask = np.concatenate([q["masks"] for q in arms])
        out[kind] = {}
        for i, name in enumerate(names[1:], 1):
            d = {}
            for j, group in enumerate(labels):
                sel = mask[..., j]
                result = measure(errors[i], sel, ep, errors[0])
                result["relative_percent"] = 100 * (result["mean"] / result["reference"] - 1)
                result["by_seed_percent"] = [
                    float(
                        100
                        * (
                            q["errors"][i][q["masks"][..., j]].mean()
                            / q["errors"][0][q["masks"][..., j]].mean()
                            - 1
                        )
                    )
                    for q in arms
                ]
                d[group] = result
            out[kind][name] = d
            print(kind, name, [round(v["relative_percent"], 3) for v in d.values()])
    (here / (prefix + "results.json")).write_text(json.dumps(out, indent=1, allow_nan=False) + "\n")


if __name__ == "__main__":
    if sys.argv[1] == "score":
        score()
    else:
        torch.cuda.set_per_process_memory_fraction(0.57)
        evaluate(int(sys.argv[1]), sys.argv[2])
