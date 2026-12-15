"""Measure the value of fine detail at the HUD and at a nearby zombie on the frozen world."""
import argparse
import importlib
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from saccade import chooser as C, data as D, gaze_rollout as GR, model as M, train as T
from . import evaluate as V, train as E
from .measure_mobs import Facts

HALF = V.LENGTH - 2
HUD = 44  # Centre (row 7, col 3) of the candidate's most-used HUD crop.
PLAYER = 17  # Centre (row 3, col 4).
BLUR = importlib.import_module("artifacts.experiments.20261202_eye_finetune.eye").blurred_crop
COHORTS = ("calm_day", "calm_night", "near_zombie_day", "near_zombie_night")


def cell_to_window(cell):
    r, c = np.divmod(cell, D.GRID)
    return (r.clip(1, 7)-1) * 7 + c.clip(1, 7)-1


def targets(eps, facts, count):
    rng = np.random.default_rng(562112)
    found = {k: [] for k in COHORTS}
    for i in rng.permutation(len(eps)):
        ep = eps[int(i)]
        ts = np.arange(HALF, ep.T)
        if not len(ts):
            continue
        ids = facts.indices(ep, ts)
        dark = facts.light[ids] < .5
        threat, _ = facts.coverage(ids, ("zombies", "skeletons", "arrows"))
        future_threat, _ = facts.coverage(ids+1, ("zombies", "skeletons", "arrows"))
        cells, visible, distance = facts.screen(ids, "zombies")
        next_cell, visible_next, _ = facts.screen(ids+1, "zombies")
        eligible = visible & visible_next & (distance <= 2)
        slot = np.where(eligible, distance, 100).argmin(-1)
        for band, light in (("day", ~dark), ("night", dark)):
            for label, ok in (("calm", ~threat & ~future_threat), ("near_zombie", eligible.any(-1))):
                key = f"{label}_{band}"
                valid = np.flatnonzero(light & ok)
                if not len(valid) or len(found[key]) == count:
                    continue
                j = rng.choice(valid)
                present = label == "near_zombie"
                current = int(cell_to_window(cells[j, slot[j]])) if present else PLAYER
                following = int(cell_to_window(next_cell[j, slot[j]])) if present else PLAYER
                found[key].append((int(i), int(ts[j]), current, following))
        if all(len(v) == count for v in found.values()):
            break
    return found


@torch.no_grad()
def trial(world, cfg, head, state, eps, cases, seed):
    dev = next(world.parameters()).device
    n = len(cases)
    rng = np.random.default_rng(seed)
    look = D.fixation_prior(rng, (n, V.LENGTH))
    entries = [[(ep, i+1, t, *xy) for t, xy in zip(range(tick-HALF, tick+2), look[i])]
               for i, (ep, tick, _, _) in enumerate(cases)]
    data = T.tensors(D.gather(eps, entries), dev)
    data["first"][:, 0] = True
    frame, fix = data["frames"], data["fixation"]
    # The probe's target and future sharp observation are never used for the decision.
    parts = [world.perception.periphery(x) for x in frame.flatten(0, 1).split(16)]
    p, v = (torch.cat(z).unflatten(0, (n, V.LENGTH)) for z in zip(*parts))
    prior = M.crop(frame[:, :HALF], fix[:, :HALF]).flatten(0, 1)
    g = torch.cat([world.perception.sharp(x) for x in prior.split(24)]).unflatten(0, (n, HALF))
    read, record = world.record.scan(world.record.input(p), data["first"], world.record.zero(n, dev))
    emb = world.belief.percept_embed(M.Percept(p[:, :HALF], g, v[:, :HALF], fix[:, :HALF]), record[:, :HALF])
    tokens = world.belief.tokens(emb, *(data[k][:, :HALF] for k in ("reward", "terminated", "action")))
    y, carry = world.belief(tokens, world.belief.initial(n, dev))
    b = torch.cat((torch.zeros_like(y[:, :1]), y[:, 1::2]), 1)
    context = cfg["edm"]["shortcut"]["context_signal"]
    d = world.denoiser
    code = torch.full_like(data["prev_action"], M.shortcut_code(context, d.k_max.bit_length()-1, d.k_max))
    tau = context / d.k_max
    gen = torch.Generator(device=dev).manual_seed(seed + 37)

    def draw(shape):
        return (1-tau)*torch.randn(shape, generator=gen, device=dev)

    pc = tau * p + draw(p.shape)
    vc = tau * v + draw(v.shape)
    ng = draw((n, V.LENGTH, M.G, d.inp[1].in_features))
    src = slice(HALF, HALF+1)
    hist = slice(HALF-8, HALF)
    bmem = world.belief.memory(b[:, src])
    extractor = GR.Rollout(world, head, state["mean"], state["std"],
                           torch.tensor(state["settings"]["temperature"], device=dev),
                           torch.ones((), device=dev), 32, True)
    base = GR.physical_base(d, pc[:, src], vc[:, src], read[:, src], code[:, src], data["prev_action"][:, src])
    physical = GR.current_tokens(d, base, bmem, extractor.rotary)
    windows = GR.take_windows(physical, extractor.windows)
    with torch.autocast(dev.type, enabled=False):
        features = (windows.half().float() - state["mean"]) / state["std"]
        scores = head(features)
        pure = (scores.sum(-1)/extractor.temperature).softmax(-1)

    sw = torch.as_tensor([[HUD, PLAYER, q[2]] for q in cases], device=dev)
    rng_probe = torch.as_tensor(rng.integers(49, size=n), device=dev)
    focused = (rng_probe, torch.full_like(rng_probe, HUD), torch.as_tensor([q[3] for q in cases], device=dev))
    args = (world, cfg, data, p, v, read, record, carry, b[:, src],
            world.belief.memory(b[:, hist]), g[:, hist], fix[:, hist])
    sharp_forward = world.perception.sharp
    combined = []
    for probe in focused:
        sharp = V.extract(*args, sw, probe, (pc, vc, ng), seed + 41)
        with patch.object(world.perception, "sharp", lambda pixels: sharp_forward(BLUR(pixels, world.perception.acuity))):
            coarse = V.extract(*args, sw, probe, (pc, vc, ng), seed + 41)
        combined.append(torch.stack((sharp, coarse), 1))
    measured = torch.stack(combined, 1)
    # Changing which future pixels are scored cannot change actual reward/continuation.
    torch.testing.assert_close(measured[:, :, :, :, 1:], measured[:, :1, :, :, 1:].expand(-1, 3, -1, -1, -1),
                               atol=1e-6, rtol=0)
    at = torch.arange(n, device=dev)[:, None]
    return measured.cpu().numpy(), pure.cpu().numpy(), scores[at, sw].cpu().numpy()


def reads(cases, measured, policy, scores):
    rng = np.random.default_rng(45009)

    def mean(v):
        if v.ndim != 1:
            raise ValueError("Expected one score per episode")
        boot = v[rng.integers(len(v), size=(6000, len(v)))].mean(1)
        return [float(v.mean()), *np.quantile(boot, [.025, .975]).tolist()]

    diff = measured[:, :, 0] - measured[:, :, 1]  # sharp minus its matched low-acuity crop
    sw = np.array([[HUD, PLAYER, q[2]] for q in cases])
    chosen = policy[np.arange(len(cases))[:, None], sw]
    peaked = policy.max(-1)
    return dict(n=len(policy), max_probability=mean(peaked), fraction_sites_top_above_half=float((peaked>.5).mean()),
                top_marginal=float(policy.mean(0).max()), fraction_sites_argmax_hud=float((policy.argmax(1)==HUD).mean()),
                location_probability={k: mean(v) for k, v in zip(("hud", "player", "zombie_or_player"), chosen.T)},
                hud_minus_zombie_learned_normalized={k:mean(v) for k,v in zip(("outcome","visual"), (scores[:,0]-scores[:,2]).T)},
                sharp_hud_minus_zombie_uniform_probe={k:mean(v) for k,v in zip(V.METRICS,
                                                                                 (measured[:,0,0,0]-measured[:,0,0,2]).T)},
                sharp_minus_coarse={
                    str(i): {str(j): {k: mean(x) for k,x in zip(V.METRICS, diff[:, i, j].T)} for j in range(3)}
                    for i in range(3)})


def run(out, count):
    ck = E.load(out.parent / "train/eye_5000.pt")
    device = torch.device("cuda")
    cfg, world = E.load_world(device)
    assert E.fingerprint(world) == ck["fingerprint"]
    state = ck["eye"]
    for k in ("mean", "std"):
        state[k] = state[k].to(device)
    head = E.ARM.LookHead(2*world.denoiser.W).to(device).eval()
    head.load_state_dict(state["candidate"])
    eps = D.load_split(cfg)["dev"]
    blocks = targets(eps, Facts(), count)
    all_results = {}
    for name, cases in blocks.items():
        assert len(cases) == count, (name, len(cases))
        measured = []
        for i in range(0, len(cases), 4):
            with T.autocast(device, cfg):
                measured.append(trial(world, cfg, head, state, eps, cases[i:i+4], 65128 + i*13))
        output = reads(cases, *(np.concatenate(z) for z in zip(*measured)))
        all_results[name] = output
        print(name, json.dumps(output), flush=True)
    (out / "gaze_value.json").write_text(json.dumps(all_results, indent=2) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("directory", type=Path)
    ap.add_argument("--count", type=int, default=48)
    cli = ap.parse_args()
    run(cli.directory, cli.count)
