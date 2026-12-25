"""Functional addresses. Which current token, replaced from a different game, changes the movement distribution?
On ordinary TRAIN only, using the already-fitted joint scene/command model. No geometry or terrain supervision."""

from .access import locomotion, source, fit, evaluate
from .common import torch, OUT, guard, log
from .dataset import read
from .fit import rebuild, SEEDS
import sys


@torch.no_grad()
def addressing(model, d, acts):
    i = torch.randperm(len(d["target"]), generator=torch.Generator().manual_seed(7734))[:256]
    base = d["world"]
    scores = torch.zeros(17, 81)
    for a in acts:
        for sel in i.split(16):
            x = base[sel].float()
            alt = base[sel ^ 128].float()
            ids = torch.full_like(sel, int(a))
            z = model({"second": x}, ids).softmax(-1)
            # Compute the finite replacement exactly, including the nonlinear normalization.
            for k in torch.arange(81).split(9):
                u = x[:, None].expand(-1, len(k), -1, -1).clone()
                u[:, torch.arange(len(k)), k] = alt[:, k]
                changed = (
                    model({"second": u.flatten(0, 1)}, ids.repeat_interleave(len(k)))
                    .softmax(-1)
                    .view(len(sel), len(k), -1)
                )
                scores[a, k] += 0.5 * (z[:, None] - changed).abs().sum(-1).sum(0)
    scores /= len(i)
    focus = torch.zeros_like(scores)
    focus[acts, scores[acts].argmax(1)] = 1
    return focus, scores[acts].topk(3).values


def run():
    guard()
    tr = read("train")
    emp = locomotion()
    active = torch.where(emp.any(1))[0]
    examples = [source(x, active) for x in [tr, read("val")]]
    for seed in SEEDS[:2]:
        path = OUT / f"effect{seed}.pt"
        if path.is_file():
            continue
        att, mi = addressing(rebuild("motion", "world", seed), tr, active)
        log(seed, mi, att[active].argmax(1))
        models = {k: fit(examples, k, seed, att) for k in ["sensor", "att"]}
        torch.save(dict(mi=mi, weights=models, att=att, emp=emp), path)


if __name__ == "__main__":
    if "--report" in sys.argv:
        evaluate("effect", "prospective_effect")
    else:
        run()
