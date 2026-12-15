"""Frozen P1.5 audit of matched drink histories and natural thirst variation.

Run with MAMBA_DETERMINISTIC=1, JAX_PLATFORMS=cpu, and --out PATH.
The diagnostic edits only the drink glyph in the first eight frames of each
pair. It checks the renderer atlas on the original frames before editing.
"""

import argparse
from collections import Counter
import importlib
import json
from pathlib import Path

import numpy as np
import torch
from craftax.craftax_classic.constants import Action
from torch.nn import functional as F

from saccade import model as M, train as TR
from saccade.eval import s1 as S

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
FAST = importlib.import_module("artifacts.experiments.20261122_rule_change.fast_channel")
ATLAS = ROOT / "artifacts/experiments/20261104_learned_fine_candidates/hud_atlas.npy"
DRINK = 2
DRINK_CELL = 65
ROWS, COLS = slice(49, 56), slice(14, 21)
LAGS = ((1, 7), (9, 32), (33, 96))
PRE = 8


def natural_variation(path):
    """Count value changes and uninterrupted intervals between natural drops."""
    with np.load(path) as label:
        drink = label["s_body"][:, DRINK].astype(int)
        sleep = label["s_sleep"].reshape(-1).astype(bool)
        action = label["t_action"].reshape(-1)
        lengths = label["ep_T"]
    increments = Counter()
    intervals = {"awake": Counter(), "asleep": Counter()}
    so = ao = 0
    for length in lengths:
        delta = np.diff(drink[so:so + length + 1])
        inc = delta[delta > 0]
        increments.update(inc.tolist())
        sl = sleep[so:so + length + 1]
        act = action[ao:ao + length]
        drops = np.flatnonzero(delta == -1)
        for start, end in zip(drops, drops[1:]):
            # A capped water action can reset the clock without raising the digit.
            if (act[start + 1:end + 1] == Action.DO.value).any():
                continue
            band = sl[start + 1:end + 2]
            if not band.any():
                intervals["awake"][int(end - start)] += 1
            if band.all():
                intervals["asleep"][int(end - start)] += 1
        so += length + 1
        ao += length
    return {"episodes": len(lengths), "transitions": int(ao),
            "positive_drink_changes": dict(increments), "uninterrupted_drop_intervals": intervals}


def select_pairs(rows, labels, atlas, per_band):
    """Select by simulator labels, keeping at most one query per episode per band."""
    offsets = np.r_[0, np.cumsum(labels["ep_T"] + 1)]
    keys = S.episodes(labels)
    rng = np.random.default_rng(22112026)
    for lower, upper in LAGS:
        pairs = []
        for ix in rng.permutation(len(rows)):
            row = rows[ix]
            e = row["e"]
            values = labels["s_body"][offsets[e]:offsets[e + 1], DRINK].astype(int)
            for observed, query in zip(row.get("A", []), row.get("A", [])[1:]):
                t, q = observed["t"], query["t"]
                if not (lower <= q - t <= upper and t >= PRE and query["prev"] <= 5):
                    continue
                earlier = values[t - PRE:t]
                if not ((earlier >= 2).all() and (earlier <= 7).all() and (np.diff(earlier) <= 0).all()):
                    continue
                if not (values[t] == earlier[-1] + 1 and values[q] == query["prev"] + 1):
                    continue
                ep = keys[e]
                data = FAST.RP.episode_fields(ep.shard, ep.slot)
                act = data["actions_taken"][t - PRE:q].numpy()
                if np.any(act[:PRE - 1] == Action.DO.value):
                    continue
                frames = data["observations"][t - PRE:q + 1].numpy()
                if not np.array_equal(frames[:, ROWS, COLS], atlas[values[t - PRE:q + 1]]):
                    continue
                cf = frames.copy()
                cf[:PRE, ROWS, COLS] = atlas[earlier - 1]
                reward = data["rewards"][t - PRE:q].numpy()
                terminated = data["terminated"][t - PRE:q].numpy()
                target = values[q - 1]
                pairs.append((e, q, q - t, frames, cf, reward, terminated, act, int(target),
                              (int(earlier[-1]), int(values[t]))))
                break
            if len(pairs) == per_band:
                break
        yield lower, upper, pairs


def digit_codebook(model, atlas, p, v):
    """Independent nearest-renderer-code decoder, using the frame's own lighting."""
    perception = model.perception
    glyphs = torch.from_numpy(atlas).to(p.device).permute(0, 3, 1, 2).float()
    glyphs = F.adaptive_avg_pool2d(glyphs, perception.acuity).round().flatten(1) / 127.5 - 1
    h = glyphs[None].expand(len(p), -1, -1)
    for layer, film in zip(perception.p_layers, perception.film):
        gain, shift = film(v)[:, None].chunk(2, -1)
        h = F.gelu(layer(h)) * (1 + gain) + shift
    codes = M.out_map(perception.p_out(h), perception.s)
    return (codes.float() - p[:, DRINK_CELL, None, :].float()).square().mean(-1).argmin(1).cpu().tolist()


def rms(a, b):
    return float((a.float() - b.float()).square().mean().sqrt())


@torch.no_grad()
def predict(model, cfg, readers, atlas, pair, draws):
    e, q, lag, a, b, rew, ended, acts, last_digit, evidence = pair
    sa, sb = [FAST.episode_state(model, cfg, frames, rew, ended, acts, e) for frames in (a, b)]
    _, pa, ra, ma = sa
    _, pb, rb, mb = sb
    t = len(a) - 1
    ix = [PRE - 1, PRE, t - 1, t]

    def decode(p, v):
        with TR.autocast(FAST.DEV, cfg):
            return digit_codebook(model, atlas, p, v)

    real = [decode(p.p[0, ix], p.v[0, ix]) for p in (pa, pb)]
    expected = [[evidence[0], evidence[1], last_digit, last_digit + 1],
                [evidence[0] - 1, evidence[1], last_digit, last_digit + 1]]
    responses = {}
    for rule, st in (("plus1_history", sa), ("plus2_history", sb)):
        p, v = zip(*(FAST.C4.samples(model, cfg, st, e, [t], d) for d in range(draws)))
        p, v = torch.cat(p), torch.cat(v)
        responses[rule] = {"codebook": decode(p, v), "reader": FAST.drink_digit(readers, p, v).tolist()}
    with TR.autocast(FAST.DEV, cfg):
        ar, br = model.denoiser.record_read(ra[0, -1, DRINK_CELL]), model.denoiser.record_read(rb[0, -1, DRINK_CELL])
    return {"episode": e, "query_frame": q, "lag": lag, "start_digit": last_digit,
            "real_digits": real, "expected_real_digits": expected, "draws": responses,
            "recent_periphery_rms": rms(pa.p[:, t - PRE:t], pb.p[:, t - PRE:t]),
            "drink_record_rms": rms(ra[0, -1, DRINK_CELL], rb[0, -1, DRINK_CELL]),
            "drink_record_read_rms": rms(ar, br), "belief_rms": rms(ma[0, -1], mb[0, -1])}


def summarize(rows, draws):
    rng = np.random.default_rng(17)
    report = {"pairs": len(rows), "draws": draws,
              "real_digit_accuracy": float(np.mean([np.array(r["real_digits"]) == r["expected_real_digits"] for r in rows]))}
    for key in ("recent_periphery_rms", "drink_record_rms", "drink_record_read_rms", "belief_rms"):
        report[key] = {"median": float(np.median([r[key] for r in rows])),
                       "fraction_nonzero": float(np.mean([r[key] != 0 for r in rows]))}
    for decoder in ("codebook", "reader"):
        report[decoder] = {}
        for increment in (1, 2):
            a, b = (np.array([np.mean(np.asarray(r["draws"][rule][decoder]) == r["start_digit"] + increment)
                              for r in rows]) for rule in ("plus1_history", "plus2_history"))
            ix = rng.integers(0, len(rows), (4000, len(rows)))
            report[decoder][f"plus{increment}"] = {"plus1_history": float(a.mean()), "plus2_history": float(b.mean()),
                                                      "delta": float((b - a).mean()),
                                                      "ci95": np.quantile((b - a)[ix].mean(axis=1), [.025, .975]).tolist()}
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--per-band", type=int, default=24)
    parser.add_argument("--draws", type=int, default=8)
    parser.add_argument("--natural-only", action="store_true")
    args = parser.parse_args()
    result = {"natural": {name: natural_variation(S.LABELS / f"s0_{name}_labels.npz") for name in ("train", "dev")}}
    if not args.natural_only:
        model, cfg = FAST.AI.load(FAST.C5.CK)
        model.requires_grad_(False).eval()
        readers = FAST.S2.load_readers(model, cfg)
        atlas = np.load(ATLAS)[DRINK]
        with np.load(S.LABELS / "s0_dev_labels.npz") as labels:
            labels = {k: labels[k] for k in ("s_body", "ep_T", "ep_shard", "ep_slot", "ep_eps")}
        sources = json.loads((HERE / "fast_channel_units.json").read_text())
        result["checkpoint_sha256"] = TR.file_sha256(FAST.C5.CK)
        result["matched"] = {}
        for lower, upper, pairs in select_pairs(sources, labels, atlas, args.per_band):
            assert pairs, (lower, upper)
            print(f"{lower}-{upper}: {len(pairs)} matched episodes", flush=True)
            rows = [predict(model, cfg, readers, atlas, pair, args.draws) for pair in pairs]
            summary = summarize(rows, args.draws)
            result["matched"][f"{lower}-{upper}"] = {"summary": summary, "units": rows}
            print(f"{lower}-{upper}", json.dumps(summary), flush=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
