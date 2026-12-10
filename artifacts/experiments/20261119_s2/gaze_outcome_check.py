"""Frozen P1.5 passive-look intervention at a one-step, real-history dream start.

Draw the physical tokens once. For map and HUD fixations separately, estimate the
crop-marginal outcome distribution with paired generation noise. Integrate over
all reward bins for termination, as the continuation head conditions on reward.
"""

import argparse
import importlib
import json
import os
from dataclasses import replace
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import numpy as np
import torch

from saccade import model as M, train as TR
from saccade.eval import s1 as S

C2 = importlib.import_module("artifacts.experiments.20261120_switching_dissection.c2_eye")
DEVICE = C2.DEV
CHECKPOINT = C2.RUN / "ckpt_10.pt"
FIXATIONS = ((3, 4), (7, 4))
SEED = 20261122
METRICS = ("expected_reward", "p_positive", "p_negative", "p_death")


def select(labels, prefix, count):
    offsets = np.r_[0, np.cumsum(labels["ep_T"] + 1)]
    transitions = np.r_[0, np.cumsum(labels["ep_T"])]
    dist = np.abs(labels["s_zombies_p"].astype(int) - labels["s_pos"][:, None]).sum(-1)
    adjacent = (labels["s_zombies_m"] & (dist == 1)).any(1)
    health = labels["s_body"][:, 0].astype(int)
    rng = np.random.default_rng(SEED)
    eligible = {key: {} for key in ("positive", "damage_near_zombie", "quiet")}
    for e, length in enumerate(labels["ep_T"]):
        t = np.arange(prefix, min(int(length), 512) + 1)
        s = offsets[e] + t
        r = labels["t_reward"][transitions[e] + t - 1]
        cases = {
            "positive": r > 0.5,
            "damage_near_zombie": (r < 0) & (health[s] < health[s - 1]) & adjacent[s - 1],
            "quiet": (r == 0) & (health[s] == health[s - 1]) & ~adjacent[s - 1],
        }
        for group, mask in cases.items():
            if mask.any():
                eligible[group][e] = t[mask]
    used = set()
    for group in sorted(eligible, key=lambda key: len(eligible[key])):
        candidates = sorted(set(eligible[group]) - used)
        for e in rng.choice(candidates, size=count, replace=False):
            used.add(e)
            yield group, int(e), int(rng.choice(eligible[group][e]))


def repeat(x, draws):
    return x.expand(draws, *x.shape[1:])


def crop_draws(den, cfg, p, v, g_shape, prev_action, memory, fix, cache, draws, seed):
    """Stage two of M.sample with the exact same noise at both fixations."""
    k = den.k_max
    ladder, step, dt = M.shortcut_ladder(cfg)
    clamp = cfg["perception"]["periphery"]["tanh_clamp"]
    gen = torch.Generator(device=p.device).manual_seed(seed)
    tc = cfg["edm"]["shortcut"]["context_signal"]
    signal = tc / k

    def code(s, e):
        return torch.full((draws, 1), M.shortcut_code(s, e, k), device=p.device)

    pc, vc = (signal * repeat(x, draws) + (1 - signal) * torch.randn(
        (draws, *x.shape[1:]), generator=gen, device=p.device) for x in (p, v))
    g = torch.randn((draws, *g_shape[1:]), generator=gen, device=p.device)
    kept = []
    for i, (s, tau) in enumerate(ladder):
        if i == 0:
            output, _ = den.step((pc, g, vc), (code(tc, k.bit_length() - 1), code(s, step)),
                                 prev_action, memory, fix, cache, kept)
            prediction = output[1]
        else:
            prediction = den.glimpse_step(g, code(s, step), prev_action, fix, cache, kept)
        g = g + (prediction.float().clamp(-clamp, clamp) - g) / (1 - tau) * dt
    return g


@torch.inference_mode()
def evaluate(model, cfg, episodes, e, t, draws):
    index = {e: replace(episodes[e], T=t)}
    batch, percept, record, bp = C2.episode(model, cfg, index, e)
    den = model.denoiser
    context_gen = torch.Generator(device=DEVICE).manual_seed(SEED + 103 * e + t)
    world_gen = torch.Generator(device=DEVICE).manual_seed(10_003 + 2347 * e + t)
    cache = den.new_cache()
    prefix = cfg["data"]["context_prefix"]
    with TR.autocast(DEVICE, cfg):
        belief_memory = model.belief.memory(bp)
        for j in range(t - prefix, t):
            at = np.s_[:, j:j + 1]
            cache = M.context_pass(den, tuple(x[at].float() for x in percept.parts()),
                                   batch["prev_action"][at], S.cond(belief_memory, record, at), percept.fix[at],
                                   cache, cfg, context_gen)
        _, _, state = S.history(model, percept.p[:, :t])
        at = np.s_[:, t:t + 1]
        action = batch["prev_action"][at]
        memory = (belief_memory[at], state[:, None])
        p, _, v = M.sample(den, [x.shape[2:] for x in percept.parts()], action, memory,
                           percept.fix[at], cache, cfg, world_gen)
        read, _, _ = S.history(model, p, state=state)
        packed_cache = {"t": cache["t"], "kv": [(repeat(k, draws), repeat(vv, draws)) for k, vv in cache["kv"]]}
        rows, distributions = [], []
        for location in FIXATIONS:
            fix = torch.tensor(location, device=DEVICE).reshape(1, 1, 2).expand(draws, -1, -1)
            g = crop_draws(den, cfg, p, v, percept.g[at].shape, repeat(action, draws),
                           tuple(repeat(x, draws) for x in memory), fix, packed_cache, draws,
                           77_000_003 + e * 4099 + t)
            emb = S.embed(model, M.Percept(repeat(p, draws), g, repeat(v, draws), fix), repeat(read, draws))
            hidden = model.outcome.features(repeat(bp[at], draws), emb)[:, 0]
            prob = model.outcome.bin_logp(hidden).exp()
            bins = model.outcome.bin_value
            continuation = model.outcome.cont_logit(
                hidden[:, None].expand(-1, len(bins), -1), bins[None].expand(draws, -1))
            rows.append(torch.stack(((prob * bins).sum(-1), prob[:, bins > 0.5].sum(-1), prob[:, bins < -0.025].sum(-1),
                                     (prob * torch.sigmoid(-continuation.float())).sum(-1)), -1))
            distributions.append(prob.mean(0))
        values = torch.stack(rows).float().cpu().numpy()
        tv = float((distributions[0] - distributions[1]).abs().sum() / 2)
    return {"reward": float(batch["reward"][at]), "terminated": bool(batch["terminated"][at]),
            "reward_distribution_tv": tv, "values": values.tolist()}


def summarize(rows):
    values = np.asarray([r["values"] for r in rows])
    deltas = values[:, 1] - values[:, 0]
    per_case = deltas.mean(1)
    first, second = [p.mean(1) for p in np.split(deltas, 2, axis=1)]
    ids = np.random.default_rng(SEED).integers(len(rows), size=(10000, len(rows)))
    interval = np.quantile(per_case[ids].mean(1), (0.025, 0.975), axis=0)
    return {
        "cases": len(rows),
        "mean_reward_distribution_tv": np.mean([r["reward_distribution_tv"] for r in rows]),
        "metrics": {metric: {
            "map": values[:, 0, :, i].mean(),
            "hud": values[:, 1, :, i].mean(),
            "hud_minus_map_ci": interval[:, i].tolist(),
            "mean_abs_case_delta": np.abs(per_case[:, i]).mean(),
            "p90_abs_case_delta": np.quantile(np.abs(per_case[:, i]), 0.9),
            "mean_abs_delta_between_mc_halves": np.abs(first[:, i] - second[:, i]).mean(),
        } for i, metric in enumerate(METRICS)},
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--per-group", type=int, default=24)
    parser.add_argument("--draws", type=int, default=16)
    parser.add_argument("--out", type=Path, default=Path(__file__).with_suffix(".json"))
    args = parser.parse_args()
    if args.draws < 2 or args.draws % 2:
        parser.error("draws must be positive and even")
    model, cfg = C2.AI.load(CHECKPOINT)
    model.requires_grad_(False)
    torch.set_float32_matmul_precision("highest")
    labels = dict(np.load(S.LABELS / "s0_dev_labels.npz"))
    episodes = S.episodes(labels)
    rows = []
    for group, e, t in select(labels, cfg["data"]["context_prefix"], args.per_group):
        rows.append({"group": group, "episode": e, "t": t, **evaluate(model, cfg, episodes, e, t, args.draws)})
        print(len(rows), group, e, t, flush=True)
    groups = {group: summarize([row for row in rows if row["group"] == group]) for group in sorted({r["group"] for r in rows})}
    result = {"checkpoint": str(CHECKPOINT), "seed": SEED, "draws_per_fixation": args.draws,
              "fixations": FIXATIONS, "metric_order": METRICS, "groups": groups, "rows": rows}
    args.out.write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(groups, indent=1), flush=True)


if __name__ == "__main__":
    main()
