"""Read the representation before the world projects it into periphery tokens."""
import torch

from saccade import model as M


class Capture:
    def __init__(self):
        self.physical = None

    def sample(self, sample, den, *args, cfg, guided, **kwargs):
        phases = len(M.shortcut_ladder(cfg)[0])
        # On a guided step the conditioned pass precedes the null-action pass.
        wanted = (phases - 1) * (2 if guided else 1)
        count = 0

        def see(_module, inputs):
            nonlocal count
            if count == wanted:
                self.physical = inputs[0][0, 0].detach()
            count += 1

        hook = den.out[0].register_forward_pre_hook(see)
        try:
            result = sample(den, *args, **kwargs)
        finally:
            hook.remove()
        if self.physical is None or count != phases * (2 if guided else 1) + 1:
            raise RuntimeError("The native sampler's physical pass contract changed")
        return result


class Supplement:
    def __init__(self, reader, path, player_only=False):
        from .hidden_evidence import ActorHead, detect

        state = torch.load(path, weights_only=True, map_location="cpu")
        if state["reader"] != reader.bundle_sha256:
            raise ValueError("The actor supplement belongs to another reader")
        self.head = ActorHead(torch.zeros(1, 81, state["actor"]["mean"].numel()))
        self.head.load_state_dict(state["actor"])
        self.head.eval().requires_grad_(False)
        self.limit, self.detect = state["cut"], detect
        self.player_only = player_only

    def step(self, read, features):
        if features is None or read["phase"] != 0 or read["frightened"]:
            return read
        points = [read["pac"], *read["ghosts"]]
        actors = 1 if self.player_only else len(points)
        if all(p is not None for p in points[:actors]):
            return read
        xy, score = self.detect(self.head, features[None].float())
        for i, p in enumerate(points[:actors]):
            if p is None and score[0, i] >= self.limit[i]:
                points[i] = tuple(xy[0, i].tolist())
        return {**read, "pac": points[0], "ghosts": points[1:]}
