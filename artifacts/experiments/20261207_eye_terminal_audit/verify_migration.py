"""Check the shared-coin choice and optionally the full checkpoint round-trip."""
import argparse
from pathlib import Path

import torch

from . import grader_v2 as G


def check_sampler():
    head = torch.nn.Linear(3, 2)
    x = torch.arange(4 * 49 * 3).reshape(4, 49, 3).float() / 1_000
    mean, std = torch.zeros(3), torch.ones(3)
    temp, fraction = torch.tensor(.125), torch.tensor(.2)
    valid = torch.tensor([True, True, False, True])
    draws = torch.tensor([[.37, .9, .8], [.14, .1, .8], [.8, .1, .6], [.55, .8, .9]], dtype=torch.float64)
    choice, prob = G.paired_choices(head, x, mean, std, temp, fraction, draws, valid)
    normal = (draws[:, 0] * 49).long()
    assert torch.equal(choice[[0, 2, 3]], normal[[0, 2, 3]])
    expected = torch.searchsorted(G.GR.probabilities(head, x, mean, std, temp, torch.ones(())).double().cumsum(-1)[1],
                                  draws[1, 2]).clamp(max=48)
    assert choice[1] == expected
    reference = G.GR.probabilities(head, x, mean, std, temp, fraction)
    torch.testing.assert_close(prob[valid], reference[valid], rtol=0, atol=0)
    torch.testing.assert_close(prob[~valid], torch.full_like(prob[~valid], 1/49))
    print("shared coin preserves uniform choices and the exact mixture probabilities")


def equal(a, b):
    if torch.is_tensor(a):
        return torch.equal(a, b)
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(equal(v, b[k]) for k, v in a.items())
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(equal(x,y) for x,y in zip(a,b))
    if hasattr(a, "__dataclass_fields__"):
        return all(equal(getattr(a,k), getattr(b,k)) for k in a.__dataclass_fields__)
    return a == b


def check_checkpoint(source, staged):
    a = torch.load(source, map_location="cpu", weights_only=False, mmap=True)
    b = torch.load(staged, map_location="cpu", weights_only=False, mmap=True)
    for key, value in a.items():
        if key not in ("cfg", "provenance", "fixation_controller"):
            assert equal(value, b[key]), key
    before, after = a["fixation_controller"], b["fixation_controller"]
    for key, value in before.items():
        if key not in ("published", "rung", "served_version", "last_validation_frame"):
            assert equal(value, after[key]), key
    assert b["grader_migration"]["qualified"] is False
    assert a["cfg"]["data"] == b["cfg"]["data"] and a["cfg"]["p1"]["frames"] == b["cfg"]["p1"]["frames"]
    print("real checkpoint round-trip preserved world, optimizer, RNG, stream, record, candidate and trace state")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path)
    parser.add_argument("--staged", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    check_sampler()
    if args.source:
        check_checkpoint(args.source, args.staged)


if __name__ == "__main__":
    main()
