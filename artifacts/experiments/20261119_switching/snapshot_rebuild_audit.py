"""Time P1.5 episode-state rebuilds and compare recent-prefix restarts.

This times perception, the record, and recurrent belief on preloaded recorded
frames. It omits disk access, the denoiser context cache, and unbuilt agent tokens.
"""

import argparse
import importlib
import json
import os
from pathlib import Path
from time import perf_counter

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import numpy as np
import torch

from saccade import data as D, model as M, train as TR
from saccade.eval import s1 as S

HERE = Path(__file__).resolve().parent
S2 = importlib.import_module("artifacts.experiments.20261119_s2.s2")
DEVICE = S2.DEV
SEED = 20261123
PREFIXES = (256, 1024, 2048)


def real_stream(ep, end, seed):
    rng = np.random.default_rng(seed)
    fix = D.fixation_prior(rng, (end,))
    recs = [[(0, 1, t, *map(int, fix[t])) for t in range(end)]]
    return D.gather([ep], recs)


@torch.inference_mode()
def encode(model, cfg, raw, start, end):
    torch.cuda.synchronize(DEVICE)
    tick = perf_counter()
    record = model.record.zero(1, DEVICE)
    carry = model.belief.initial(1, DEVICE)
    for pos in range(start, end, 256):
        stop = min(pos + 256, end)
        chunk = TR.tensors({k: raw[k][:, pos:stop] for k in
                            ("frames", "fixation", "reward", "terminated", "action", "first")}, DEVICE)
        with TR.autocast(DEVICE, cfg):
            p = model.perception(chunk["frames"], chunk["fixation"])
            _, states = model.record.scan(model.record.input(p.p, p.g, p.fix), chunk["first"], record)
            obs = model.belief.percept_embed(p, states)
            y, carry = model.belief(model.belief.tokens(obs, chunk["reward"], chunk["terminated"], chunk["action"]), carry)
            record, predicted_belief = states[:, -1].contiguous(), y[:, -1].contiguous()
    torch.cuda.synchronize(DEVICE)
    return 1000 * (perf_counter() - tick), (record, predicted_belief)


@torch.inference_mode()
def forecast(model, state):
    _, belief = state
    hidden = model.outcome.features(belief.float(), None)
    bins = model.outcome.bin_value
    p = model.outcome.bin_logp(hidden).exp()
    cont = model.outcome.cont_logit(hidden[:, None].expand(-1, len(bins), -1), bins[None])
    return np.array([p[:, bins > 0.5].sum().item(), p[:, bins < -0.025].sum().item(),
                     (p * torch.sigmoid(-cont.float())).sum().item()])


def rebuild():
    model, cfg = S2.AI.load(S2.P15)
    model.requires_grad_(False).eval()
    labels = dict(np.load(S.LABELS / "s0_dev_labels.npz"))
    eps = S.episodes(labels)
    eligible = np.flatnonzero(labels["ep_T"] > max(PREFIXES))
    selected = np.sort(np.random.default_rng(SEED).choice(eligible, 6, replace=False))
    samples = []
    for episode in selected:
        raw = real_stream(eps[episode], max(PREFIXES), SEED + int(episode))
        encode(model, cfg, raw, 0, 256)
        for end in PREFIXES:
            times, full = zip(*(encode(model, cfg, raw, 0, end) for _ in range(3)))
            time_short, short = encode(model, cfg, raw, end - 256, end)
            full = full[-1]
            deltas = [(x.float() - y.float()).square().mean().sqrt().item() for x, y in zip(full, short)]
            samples.append({"episode": int(episode), "end": end, "full_ms": sorted(times)[1], "suffix_ms": time_short,
                            "record_rms": deltas[0], "predicted_belief_rms": deltas[1],
                            "full_forecast": forecast(model, full).tolist(),
                            "suffix_forecast": forecast(model, short).tolist()})
        print(episode, [(r["end"], round(r["full_ms"], 1), round(r["predicted_belief_rms"], 3))
                        for r in samples if r["episode"] == episode], flush=True)
    return {
        "checkpoint": str(S2.P15),
        "forecast_order": ["positive_reward", "negative_reward", "termination"],
        "rows": samples,
        "summary": {
            str(end): {
                "median_full_ms": float(np.median([r["full_ms"] for r in samples if r["end"] == end])),
                "median_suffix_ms": float(np.median([r["suffix_ms"] for r in samples if r["end"] == end])),
                "median_predicted_belief_rms": float(np.median([r["predicted_belief_rms"]
                                                             for r in samples if r["end"] == end])),
                "mean_abs_forecast_delta": np.mean([np.abs(np.subtract(r["full_forecast"], r["suffix_forecast"]))
                                                    for r in samples if r["end"] == end], axis=0).tolist(),
                "max_abs_forecast_delta": np.max([np.abs(np.subtract(r["full_forecast"], r["suffix_forecast"]))
                                                  for r in samples if r["end"] == end], axis=0).tolist(),
            } for end in PREFIXES
        },
    }


def replay_shares(corpus=2_558_440):
    """Expected mass with transition-uniform sampling and one fresh stream per cycle."""
    rows = []
    for real in (256, 10_000, 100_000, 1_000_000):
        for ratio in (16, 32):
            uniform = real / (real + corpus)
            queued = 1 / ratio
            rows.append({"real_steps": real, "ratio": ratio, "uniform_live_share": uniform,
                         "live_share_with_priority_queue": queued + (1 - queued) * uniform})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path(__file__).with_suffix(".json"))
    args = parser.parse_args()
    torch.set_float32_matmul_precision("highest")
    result = {"replay_mixture": replay_shares(), "rebuild": rebuild()}
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result["rebuild"]["summary"], indent=2))


if __name__ == "__main__":
    main()
