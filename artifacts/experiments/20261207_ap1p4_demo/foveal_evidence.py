"""Compare coarse and coarse-plus-sharp readout on identical cells and fixed worlds."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from saccade import data as D, model as M

from .one_step import PANEL, P, G, roots, SOURCE


def examples(rgb, coarse, fine, fix):
    """The crop's known encoder token order, with the same cell labels for both readers."""
    yx = fix[:, None, :] + torch.cartesian_prod(torch.arange(-1, 2), torch.arange(-1, 2))[None]
    ix = yx[..., 0] * 9 + yx[..., 1]
    p = coarse.gather(1, ix[..., None].expand(-1, -1, coarse.shape[-1]))
    data = torch.cat((p, fine), -1).float()
    targets = []
    for f in rgb:
        names = P.PIXELS.sprites(f)
        xy = np.asarray([(np.nan, np.nan) if names[k] is None else names[k][:2] for k in ("pacman", *G.NAMES)])
        present = np.isfinite(xy[:, 0])
        cell = np.where(present, (xy[:, 1] // 32).clip(0, 8) * 9 + (xy[:, 0] // 32).clip(0, 8), 81)
        targets.append(cell.astype(np.int64))
    return data, (ix[..., None] == torch.as_tensor(np.stack(targets))[:, None]).float()


@torch.inference_mode()
def train_tape(model, episodes):
    rng = np.random.default_rng(70535)
    legal = [i for i, e in enumerate(episodes) if e.T > 128]
    x, labels = [], []
    for i in rng.permutation(legal)[:64]:
        e = episodes[i]
        a = int(rng.integers(64, e.T - 23))
        for offset in (0, 12):
            rgb = D.frames_of(e, a + offset, a + offset + 11)
            fix = torch.as_tensor(D.fixation_prior(rng, (len(rgb),))).long()
            obs = model.perception(torch.from_numpy(rgb), fix)
            features, y = examples(rgb, obs.p, obs.g, fix)
            x.append(features)
            labels.append(y)
    return torch.cat(x), torch.cat(labels)


@torch.inference_mode()
def test_tape(model, cfg, episodes, mode, limit, freeze, seed):
    rng = np.random.default_rng(seed)
    cases = roots(episodes, freeze, limit)
    out = {}
    for cohort, rows in cases.items():
        collected = {"real": [], "dream": []}
        for i, t in rows:
            e = episodes[i]
            rgb = D.frames_of(e, t, t)
            fix = torch.as_tensor(D.fixation_prior(rng, (1,))).long()
            real = model.perception(torch.from_numpy(rgb), fix)
            collected["real"].append(examples(rgb, real.p, real.g, fix))
            if mode == "native":
                cache, _, b, _, record, shapes = PANEL.warm_short(model, cfg, episodes, i, t, 48)
                state = D.episode_fields(e)
                act = state["actions_taken"][t - 1].view(1, 1).long()
                drawn = M.sample(model.denoiser, shapes, act, (model.belief.memory(b), record[:, None]),
                                 fix[:, None], cache, cfg, torch.Generator().manual_seed(8888 + 17 * i + t))
                collected["dream"].append(examples(rgb, drawn[0][:, 0], drawn[1][:, 0], fix))
        for k, v in collected.items():
            out.setdefault(k, []).extend(v)
        print(cohort, len(rows), flush=True)
    return {k: (torch.cat([i[0] for i in batch]), torch.cat([i[1] for i in batch])) for k, batch in out.items() if batch}


def fit(x, y):
    torch.manual_seed(18133)
    x, y = x.flatten(0, 1).clone(), y.flatten(0, 1).clone()
    mean, scale = x.mean(0), x.std(0).clamp_min(.001)
    positive_weight = (len(y) / y.sum(0).clamp_min(1) - 1).clamp(max=35)
    results = {}
    for name in ("coarse", "coarse_and_fovea"):
        torch.manual_seed(20262)
        g = torch.Generator().manual_seed(1237)
        net = nn.Sequential(nn.Linear(x.shape[-1], 64), nn.GELU(), nn.Linear(64, y.shape[-1]))
        opt = torch.optim.AdamW(net.parameters(), lr=.001)
        z = ((x - mean) / scale).clamp(-8, 8)
        if name == "coarse":
            z[:, 16:] = 0
        for _ in range(400):
            idx = torch.randint(len(z), (256,), generator=g)
            loss = F.binary_cross_entropy_with_logits(net(z[idx]), y[idx], pos_weight=positive_weight)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        results[name] = net.eval()
    return results, mean, scale


@torch.inference_mode()
def metrics(readers, mean, scale, data):
    x, y = (t.flatten(0, 1) for t in data)
    z = ((x - mean) / scale).clamp(-8, 8)
    results = {}
    for name, net in readers.items():
        q = z.clone()
        if name == "coarse":
            q[:, 16:] = 0
        l = net(q)
        out = {}
        for k, actor in enumerate(("pacman", *G.NAMES)):
            truth = y[:, k]
            ranked = truth[l[:, k].argsort(descending=True)]
            n = int(truth.sum())
            precision = ranked.cumsum(0) / torch.arange(1, len(ranked) + 1)
            out[actor] = {"positives": n, "average_precision": float((ranked * precision).sum() / n) if n else None,
                          "top_n_hits": int(ranked[:n].sum())}
        results[name] = out
    return results


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("report", type=Path)
    ap.add_argument("--per-cohort", type=int, default=20)
    args = ap.parse_args()
    torch.set_num_threads(2)
    model, cfg = SOURCE.V4.load(args.checkpoint, torch.device("cpu"))
    eps = D.load_split(cfg)
    x, y = train_tape(model, eps["train"])
    print("TRAIN frames", len(x), "positive cells", y.sum((0,1)).tolist(), flush=True)
    fitted, mean, scale = fit(x, y)
    frozen = {a["episode"] for a in SOURCE.starts()}
    samples = test_tape(model, cfg, eps["dev"], "native", args.per_cohort, frozen, 71035)
    report = dict(checkpoint=str(args.checkpoint), train_frames=len(x), dev_frames=len(samples["real"][0]),
                  tests={name: metrics(fitted, mean, scale, data) for name, data in samples.items()})
    args.report.write_text(json.dumps(report, indent=2) + "\n")
    print(report, flush=True)


if __name__ == "__main__":
    main()
