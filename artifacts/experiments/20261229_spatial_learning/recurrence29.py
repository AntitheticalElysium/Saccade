"""Replay just the neural inputs to the spatial state. All other sources of the final forecast stay fixed."""

import torch
from base29 import M, TR


def versions(model, token, hold, past, seq, first, tests):
    if not tests:
        return {}
    out = {}
    for label in tests:
        c = hold[:-1]
        memories = past
        x = seq
        if label == "no_chunks":
            c = model.belief.initial(len(token), token.device)[:-1]
        elif label == "other_chunks":
            assert len(token) > 1
            c = tuple(
                M.Mamba3Carry(*(getattr(r, n).roll(1, 0) for n in ("angle", "ssm", "k", "v"))) for r in c
            )
        elif label == "no_moments":
            memories = M.Past(past.key, past.what, torch.full_like(past.born, -1), past.now)
        elif label == "now":
            # Reset all 6 recurrent states. Calls to external moment memory stay eligible.
            x = (torch.arange(token.size(1), device=token.device) // 2 + 1)[None].expand(len(token), -1)
        elif label == "fresh":
            x = (torch.arange(token.size(1), device=token.device) // 2 + 1)[None].expand(len(token), -1)
            memories = M.Past(past.key, past.what, torch.full_like(past.born, -1), past.now)
        else:
            raise ValueError(label)
        z, _ = model.belief(token, (*c, memories), x, fresh=first)
        out["post_" + label] = z[:, ::2].detach()
    return out
