"""Verify causal sampling and replay equality in the real GPU dream loop."""

import json

import torch

from saccade import data as D

from .common import OUT
from .live import World, gather


@torch.no_grad()
def main():
    torch.set_num_threads(2)
    result = {}
    kinds = (
        ("innovation", "stationary", "rigid", "centered", "visual")
        if (OUT / "cue_ridge_73034_innovation.pt").exists()
        else ("global", "remap")
    )
    for kind in kinds:
        for writer in ("ridge", "mub_min"):
            w = World(writer, 73034, kind)
            e = [v for v in D.load_split(w.cfg)["dev"] if v.T > 80][:4]
            c = gather(w, e, [0] * 4, 56, 8811)
            warm = 48
            root = w.prefix(c, warm, 1441)
            a, b = root.fork(), root.fork()
            origin = root.xy.clone()
            poison = dict(c)
            # Scoring labels may change; generation and recurrent state must not.
            for k in ("frames", "position", "reward", "terminated"):
                poison[k] = c[k].clone()
            poison["frames"][:, warm:] = 255 - c["frames"][:, warm:]
            poison["position"][:, warm:] += 317
            poison["reward"][:, warm:] += 3
            poison["terminated"][:, warm:] = ~poison["terminated"][:, warm:]
            largest = 0.0
            steps = torch.zeros_like(origin)
            moves = []
            for h in range(8):
                t = warm + h
                nd = 4814 + h
                step = w.sampled_step(a, c["prev_action"][:, t : t + 1], nd)
                v, _, _, controls, _ = w.generate(a, c, t, step, nd)
                v2, _, _, controls2, _ = w.generate(b, poison, t, step, nd, fixed=controls)
                steps += step
                moves.append(step)
                assert torch.equal(root.xy, origin)
                assert torch.equal(a.xy, b.xy) and torch.equal(a.xy, origin + steps)
                assert torch.equal(a.bank.frame[0], a.xy) and torch.equal(b.bank.frame[0], b.xy)
                assert all(torch.equal(x, y) for x, y in zip(controls, controls2))
                largest = max(largest, (v - v2).abs().max().item(), (a.belief - b.belief).abs().max().item())
            assert largest < 1e-4, (kind, writer, largest)
            result[writer + "_" + kind] = dict(
                max_sample_or_belief_difference=largest,
                steps=32,
                moves=int(torch.cat(moves, 1).any(-1).sum()),
                parent_unchanged=True,
            )
    (OUT / ("matched_extension.json" if "innovation" in kinds else "matched_checks.json")).write_text(
        json.dumps(result, indent=2) + "\n"
    )
    print(result)


if __name__ == "__main__":
    main()
