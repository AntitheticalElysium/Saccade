"""Is half of a minibatch half of the update? Gradient and label concentration before replay."""

import torch.nn.functional as F
from .base import C, parts, write, torch
from .align import center, rms
from .fit import anchors, xy


def main():
    c = C.ckpt(6)["fixation_controller"]
    net = C.GR.LookHead(512)
    net.load_state_dict(c["candidate"])
    ns = anchors(c)

    def gradient(x, y):
        pred = net((x - c["mean"]) / c["std"])
        loss = ((center(pred) - center(y) / c["scale"]) ** 2).mean()
        grads = torch.autograd.grad(loss, net.parameters())
        return torch.cat([z.ravel() for z in grads]).detach()

    gen = torch.Generator().manual_seed(81673)
    old = torch.randint(608, (160, 16), generator=gen)
    stages = {k: xy(parts(f"labels{k}_", 40)) for k in range(7, 11)}
    current = {k: torch.cat([z[k] for z in stages.values()]) for k in [0, 1]}
    new_grad = []
    for j in range(160):
        which = j * 16 + torch.randint(16, (16,), generator=gen)
        new_grad.append(gradient(current[0][which], current[1][which]))
    new_grad = torch.stack(new_grad)
    stats = {}
    for key, (x, y) in ns.items():
        anc = torch.stack([gradient(x[j], y[j]) for j in old])
        nn = new_grad.norm(dim=1)
        oo = anc.norm(dim=1)
        together = 0.5 * (new_grad + anc)
        stats[key] = dict(
            median_anchor=oo.median(),
            median_fresh=nn.median(),
            median_ratio=(oo / nn).median(),
            anchor_larger=(oo > nn).float().mean(),
            median_overlap=F.cosine_similarity(new_grad, anc, dim=1).median(),
            median_cosine_to_fresh=F.cosine_similarity(together, new_grad, dim=1).median(),
            clipped=(together.norm(dim=1) > 1).float().mean(),
        )
        print(key, stats[key])
    periods = {}
    for stage, (x, y) in stages.items():
        loss = (center(y) / c["scale"]).square().mean(1)
        periods[stage] = dict(
            scale=rms(center(y)),
            normalized_energy=loss.mean(0),
            highest_six=loss.topk(6, dim=0).values.sum(0) / loss.sum(0),
            target_ratio=loss.mean(0)[0] / loss.mean(0)[1],
        )
    write("gradients", dict(before=stats, packets=periods))


if __name__ == "__main__":
    main()
