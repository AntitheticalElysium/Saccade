"""Fit a visual correspondence likelihood using real preceding and current views and the sensed move."""

import json
import sys

import numpy as np
import torch

from saccade import data as D
from saccade import model as M
from saccade import train as T

from .common import ORIG, OUT, Cue
from .motion import get_head


@torch.no_grad()
def dataset(enc, head, mem, episodes, rng):
    cam = Cue(mem, "identity")
    atoms = head.protos.long()
    maps = [cam.relation(d) for d in atoms.tolist()]
    result = [[], [], []]
    groups = []
    for ep in episodes:
        n = min(ep.T, 320)
        start = int(rng.integers(ep.T - n + 1))
        xs = []
        vs = []
        for first in range(start, start + n + 1, 128):
            img = torch.from_numpy(D.frames_of(ep, first, min(start + n + 1, first + 128) - 1))
            p, v = enc.periphery(img)
            xs.append(p)
            vs.append(v)
        p = torch.cat(xs)
        v = torch.cat(vs)
        step = torch.tensor(
            np.diff(D.position(T.load_cfg()["memory"]["sensor"], ep, np.arange(start, start + n + 1)), axis=0)
        )
        action = D.RP.episode_fields(ep.shard, ep.slot)["actions_taken"][start : start + n].long()
        lp = head(p[:-1], v[:-1], action)[0]
        errors = []
        for ix, ok in maps:
            diff = p[1:, ok] - p[:-1, ix[ok]]
            # Marginalize an additive appearance/lighting change common to the frame.
            diff = diff - diff.mean(1, keepdim=True)
            errors.append(diff.square().mean(1))
        result[0].append(torch.stack(errors, 1))
        result[1].append(lp)
        result[2].append((step[:, None] == atoms).all(-1).int().argmax(1))
        groups.append(n)
    return [torch.cat(r) for r in result]


def main(w, seed):
    torch.set_num_threads(2)
    out = OUT / f"likelihood_{w}_{seed}.pt"
    if out.exists():
        return
    cfg = T.load_cfg()
    m = M.M0(cfg).eval()
    m.load_state_dict(
        torch.load(ORIG / f"train_{w}_{seed}_96_16/world.pt", mmap=True, map_location="cpu", weights_only=True)
    )
    head = get_head()
    head.load_state_dict(torch.load(OUT / f"prior_{w}_{seed}.pt", map_location="cpu", weights_only=True))
    split = D.load_split(cfg)
    rng = np.random.default_rng(490817)
    train = [split["train"][j] for j in rng.choice(len(split["train"]), 160, replace=False)]
    dev = [split["dev"][j] for j in rng.choice(len(split["dev"]), 48, replace=False)]
    err, lp, y = dataset(m.perception, head, m.denoiser, train, rng)
    test = dataset(m.perception, head, m.denoiser, dev, rng)
    norm = err.mean((0, 1)).clamp_min(1e-6)
    params = torch.zeros(17, requires_grad=True)
    opt = torch.optim.LBFGS([params], lr=0.8, max_iter=180, tolerance_grad=1e-8, line_search_fn="strong_wolfe")

    def coeff():
        return torch.nn.functional.softplus(params[:16]) / norm, torch.nn.functional.softplus(params[16])

    def logits(e, p):
        precision, prior = coeff()
        return -(e * precision).sum(-1) + prior * p

    def closure():
        opt.zero_grad()
        pred = logits(err, lp)
        loss = torch.nn.functional.cross_entropy(pred, y)
        loss.backward()
        return loss

    opt.step(closure)
    with torch.no_grad():
        precision, prior = coeff()
        logits_ = logits(*test[:2])
        t = test[2]
        report = dict(
            train=len(y),
            dev=len(t),
            visual_prior_nll=torch.nn.functional.cross_entropy(logits_, t).item(),
            motor_only_nll=torch.nn.functional.nll_loss(test[1], t).item(),
            accuracy=(logits_.argmax(-1) == t).float().mean().item(),
            prior_coefficient=prior.item(),
            precision=precision.tolist(),
        )
    torch.save(dict(precision=precision.detach(), strength=prior.detach()), out)
    out.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    print(w, seed, report, flush=True)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
