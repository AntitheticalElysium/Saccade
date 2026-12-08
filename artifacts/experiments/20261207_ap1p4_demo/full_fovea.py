"""Recover a grid of display-only foveal queries from one native physical sample."""
import argparse
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch

from saccade import data as D, model as M

from .one_step import PANEL, roots, SOURCE
from .foveal_evidence import examples, fit, metrics, train_tape
from .play import load_reader


def expand(element, count):
    if element is None:
        return None
    if torch.is_tensor(element):
        return element.expand(count, *element.shape[1:])
    return tuple(expand(x, count) for x in element)


def sample_display(den, shapes, action, memory, cache, cfg, seed):
    """The native centre crop and eight extra queries share physical keys and diffusion draws."""
    step = den.step
    saved = {}

    def capture(x, code, command, mem, fix, cache, keep=None, place=None):
        out = step(x, code, command, mem, fix, cache, keep, place)
        if keep is not None and isinstance(code, tuple):
            saved.update(initial=x[1], physical=tuple(keep))
        return out

    fix = torch.full((1, 1, 2), 4, dtype=torch.long)
    start = perf_counter()
    with patch.object(den, "step", capture):
        parts = M.sample(den, shapes, action, memory, fix, cache, cfg, torch.Generator().manual_seed(seed))
    render_begin = perf_counter()
    all_fix = torch.cartesian_prod(torch.tensor([1, 4, 7]), torch.tensor([1, 4, 7]))[:, None]
    n = len(all_fix)
    g = expand(saved["initial"], n)
    ready = expand(saved["physical"], n)
    history = {**cache, "kv": expand(cache["kv"], n)}
    a = expand(action, n)
    ladder, e, d = M.shortcut_ladder(cfg)
    clamp = cfg["perception"]["periphery"]["tanh_clamp"]
    for s, tau in ladder:
        code = torch.full_like(a, M.shortcut_code(s, e, den.k_max))
        xg = den.glimpse_step(g, code, a, all_fix, history, ready)
        g = g + (xg.float().clamp(-clamp, clamp) - g) / (1 - tau) * d
    torch.testing.assert_close(g[4:5], parts[1], atol=2e-6, rtol=0)
    return expand(parts[0][:, 0], n), g[:, 0], all_fix[:, 0], (render_begin-start, perf_counter()-render_begin)


@torch.inference_mode()
def tape(model, cfg, eps, excluded, limit, reader=None):
    counts = roots(eps, excluded, limit)
    result, times, frozen_scores = {}, [], {}
    for group, subjects in counts.items():
        print("cohort", group, len(subjects), flush=True)
        for i, t in subjects:
            e = eps[i]
            rgb = D.frames_of(e, t, t)
            cache, _, b, _, record, shapes = PANEL.warm_short(model, cfg, eps, i, t, 48)
            action = D.episode_fields(e)["actions_taken"][t-1].view(1, 1).long()
            a, g, fix, cost = sample_display(model.denoiser, shapes, action, (model.belief.memory(b), record[:, None]),
                                            cache, cfg, seed=8888+17*i+t)
            times.append(cost)
            real_frames = np.repeat(rgb, len(fix), axis=0)
            real = model.perception(torch.from_numpy(real_frames), fix)
            for name, coarse, fine in (("native_full", a, g), ("real_full", real.p, real.g)):
                result.setdefault(name, []).append(examples(real_frames, coarse, fine, fix))
                if reader is not None:
                    yx = fix[:, None] + torch.cartesian_prod(torch.arange(-1, 2), torch.arange(-1, 2))[None]
                    idx = yx[..., 0] * 9 + yx[..., 1]
                    raw, _ = reader.player(coarse[:1] @ reader.matrix + reader.bias)
                    frozen_scores.setdefault(name, []).append(raw.log_softmax(-1)[0][idx])
    combined = {name: tuple(torch.cat(z) for z in zip(*values)) for name, values in result.items()}
    return combined, times, {k: torch.cat(v) for k, v in frozen_scores.items()}


@torch.inference_mode()
def compare_to_tracker(samples, scores, readers, mean, scale):
    out = {}
    for name, base in scores.items():
        x, y = samples[name]
        actual = y[..., 0].reshape(-1, 81)
        mask = actual.any(-1)
        logits = {}
        for r, net in readers.items():
            z = ((x - mean) / scale).clamp(-8, 8)
            if r == "coarse":
                z[..., 16:] = 0
            logits[r] = net(z)[..., 0]
        # Same frozen tracker plus only the increment explained by the foveal channels.
        delta = logits["coarse_and_fovea"] - logits["coarse"]
        out[name] = {"visible_frames": int(mask.sum())}
        for arm, s in (("frozen_tracker", base), ("full_fovea", logits["coarse_and_fovea"]),
                       ("tracker_plus_foveal_evidence", base + delta)):
            f = s.reshape(-1, 81)
            winner = f.argmax(-1)
            rank = actual.reshape(-1)[f.reshape(-1).argsort(descending=True)]
            precision = rank.cumsum(0) / torch.arange(1, len(rank) + 1)
            out[name][arm] = dict(correct_cell=int(actual[torch.arange(len(actual)), winner][mask].sum()),
                                  average_precision=float((rank * precision).sum() / mask.sum()))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("report", type=Path)
    ap.add_argument("--per-cohort", type=int, default=12)
    ap.add_argument("--reader", type=Path)
    args = ap.parse_args()
    torch.set_num_threads(2)
    model, cfg = SOURCE.V4.load(args.checkpoint, torch.device("cpu"))
    split = D.load_split(cfg)
    a, y = train_tape(model, split["train"])
    fitted, mean, scale = fit(a, y)
    reader = load_reader(args.reader) if args.reader else None
    if reader is not None and reader.world_sha256 != SOURCE.T.file_sha256(args.checkpoint):
        raise ValueError("The reader belongs to another checkpoint")
    samples, times, base = tape(model, cfg, split["dev"], {r["episode"] for r in SOURCE.starts()},
                                args.per_cohort, reader)
    result = dict(train_frames=len(a), dev_frames=len(times), per_frame_median_ms=np.median(times, axis=0).tolist(),
                  tests={name: metrics(fitted, mean, scale, d) for name, d in samples.items()})
    result["per_frame_median_ms"] = [1000 * t for t in result["per_frame_median_ms"]]
    result["strong_tracker_control"] = compare_to_tracker(samples, base, fitted, mean, scale)
    args.report.write_text(json.dumps(result, indent=2) + "\n")
    print(result, flush=True)


if __name__ == "__main__":
    main()
