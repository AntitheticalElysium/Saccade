"""Verify the sensory reference and residual through the true denoiser output."""

import json

import torch

from saccade import model as M
from saccade import train as T

from .common import ORIG, OUT, Cue


def main():
    torch.set_num_threads(1)
    torch.manual_seed(73101)
    cfg = T.load_cfg()
    den = M.M0(cfg).denoiser
    weights = torch.load(
        ORIG / "train_ridge_73034_96_16/world.pt", map_location="cpu", weights_only=True, mmap=True
    )
    den.load_state_dict({k[9:]: v for k, v in weights.items() if k.startswith("denoiser.")})
    den.requires_grad_(False).eval()
    x = torch.randn(2, 5, 81, 256)
    base = den.out[0](x).detach()
    p = torch.randn(2, 5, 81, 16)
    delta = torch.tensor([[[0, 0], [-1, 0], [0, 1], [0, 0], [1, 0]]] * 2)
    valid = torch.ones(2, 5, dtype=torch.bool)
    valid[:, 0] = False
    cue = Cue(den, "innovation")
    cue.prepare(delta, p, valid, torch.tensor([True, False]))
    y = den.out[0](x)
    hit = cue.features[..., -1].bool()
    prior = cue.features[..., :-1]
    assert torch.equal(y[~hit], base[~hit]) and torch.equal(y[hit], prior[hit])
    assert torch.equal(den.out[0](x[:1]), y[:1])
    # Arbitrary changes to the current-frame estimate are representable by the residual.
    loss = (y[hit] - base[hit]).square().mean()
    loss.backward()
    gn = cue.net[-1].weight.grad.norm().item()
    assert gn > 0
    with torch.no_grad():
        cue.net[-1].weight.normal_(std=0.01)
        current = den.out[0](x)
        assert torch.equal(current[~hit], base[~hit]) and not torch.equal(current[hit], prior[hit])
        # Changing a future source cannot affect the current reference.
        altered = p.clone()
        altered[:, 3:] += 300
        cue.prepare(delta, altered, valid)
        new = den.out[0](x)
        assert torch.equal(current[:, :3], new[:, :3])
    receipt = dict(
        unsupported_native_equal=True,
        zero_is_transport=True,
        teacher_subset_equal=True,
        suffix_causal=True,
        gradient_norm=gn,
        parameters=sum(x.numel() for x in cue.net.parameters()),
    )
    (OUT / "innovation_checks.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(receipt)


if __name__ == "__main__":
    main()
