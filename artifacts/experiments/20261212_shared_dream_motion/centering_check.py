"""Numerically verify the zero-mean conditional visual update and native fallback."""

import json

import torch

from saccade import model as M
from saccade import train as T

from .common import CAM, OUT, Cue


def main():
    torch.set_num_threads(1)
    torch.manual_seed(2661)
    cfg = T.load_cfg()
    m = M.M0(cfg)
    T.set_location(m, cfg)
    den = m.denoiser
    cue = Cue(den, "centered")
    B = 4
    Tn = 3
    p = torch.randn(B, Tn, 81, 16)
    hidden = torch.randn(B, Tn, 81, 256)
    ds = torch.tensor(CAM.DELTA)
    prob = torch.randn(B, Tn, len(ds)).softmax(-1)
    cue.active = False
    base = den.out[0](hidden).detach()
    average = torch.zeros_like(base)
    unsupported_equal = True
    point_equal = 0.0
    with torch.no_grad():
        for j, step in enumerate(ds):
            cue.prepare(step.expand(B, Tn, 2), p)
            cue.expected_reference(p, prob, ds.tolist())
            got = den.out[0](hidden)
            hit = cue.features[..., -1].bool()
            unsupported_equal &= torch.equal(got[~hit], base[~hit])
            average += prob[..., j, None, None] * (got - base)
            point = torch.zeros_like(prob)
            point[..., j] = 1
            cue.expected_reference(p, point, ds.tolist())
            point_equal = max(point_equal, (den.out[0](hidden) - base).abs().max().item())
    assert unsupported_equal and point_equal == 0 and average.abs().max() < 1e-6
    d = dict(
        max_abs_average_update=average.abs().max().item(),
        unsupported_exact=unsupported_equal,
        point_mass_max_abs=point_equal,
        learned_parameters=sum(a.numel() for a in cue.net.parameters()),
    )
    (OUT / "centering_check.json").write_text(json.dumps(d, indent=2) + "\n")
    print(d)


if __name__ == "__main__":
    main()
