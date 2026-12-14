"""A displacement-conditioned hidden layer. Never reads an estimated clean image or uses output registration."""

from pathlib import Path
from unittest.mock import patch
from importlib import import_module
import json
import torch
from torch import nn
import torch.nn.functional as F
from saccade import model as M, train as T

parent = "artifacts.experiments.20261214_spatial_motion."
W = import_module(parent + "world")
B = import_module(parent + "common")
S = import_module(parent + "spatial")
R = import_module(parent + "dreams")
live = W.live
old = W.prev
ROOT = Path(__file__).resolve().parent
OUT = ROOT / "run"
ARMS = ("native", "spatial")


def dump(path, x):
    p = path.with_suffix(".partial")
    p.write_text(json.dumps(x, indent=1, allow_nan=False) + "\n")
    p.replace(path)


def path_for(seed, arm, variant):
    return OUT / f"{arm}_{seed}_{variant}.pt"


class ViewAdapter(nn.Module):
    def __init__(self, den, variant):
        super().__init__()
        self.variant = variant
        self.abstract = variant == "abstract"
        self.width = den.W
        loc = den.place.location
        self.register_buffer("world", loc.world.clone(), persistent=False)
        self.register_buffer("omega", loc.W.clone(), persistent=False)
        self.register_buffer("cam", loc.psi.clone(), persistent=False)
        self.register_buffer(
            "null", torch.as_tensor(den.place.null, device=loc.W.device).clone(), persistent=False
        )
        self.key_dim = loc.W.shape[0]
        self.temp = nn.Parameter(torch.tensor(3.0))
        self.control = nn.Sequential(nn.Linear(self.key_dim * 2, 64), nn.SiLU(), nn.Linear(64, 32))
        self.net = nn.Sequential(
            nn.Linear(self.width + 32 + 17 + 16, 192), nn.SiLU(), nn.Linear(192, self.width)
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self.context = None
        if variant == "contrast":
            self.register_buffer("mean_move", torch.zeros(den.action.num_embeddings, 2))
            self.gain = nn.Linear(2, 192, bias=False)
            nn.init.normal_(self.gain.weight, std=1.0)
            self.net[-1].bias = None

    def input(self, step, previous, action=None):
        if self.variant == "contrast":
            innovation = step.float() - self.mean_move[action.clamp_min(0)]
            self.modulation = self.gain(innovation)[:, :, None]

        # A query at the next place attends to previous observations and a learned-camera null.
        # Continuous in measured displacement. No enumerated motion alternatives at inference.
        with torch.autocast(step.device.type, enabled=False):
            phi = step.float() @ self.omega.T
            code = lambda t: torch.cat((t.cos(), t.sin()), -1)
            query = code(phi[:, :, None] + self.cam)
            keys = code(self.cam)
            score = query @ keys.T / self.key_dim
            score = score.masked_fill(~self.world, -100.0)
            logits = F.pad(score, (0, 1), value=0.0) + F.pad(self.null.reshape(1), (M.N, 0))
            weights = (self.temp.exp().clamp_max(128) * logits).softmax(-1)[..., :-1] * self.world[:, None]
            att = weights @ previous.float()
            source = torch.cat([att, weights.sum(-1, keepdim=True)], -1)
            if self.abstract:
                source = torch.zeros_like(source)
        move = self.control(code(phi))[:, :, None].expand(-1, -1, M.N, -1)
        self.context = torch.cat([move, source, previous.float()], -1)
        self.round = 0

    def apply_hidden(self, mod, inputs, out):
        if self.context is None or out[0].shape[2] == M.G:
            return out
        self.round += 1
        if self.variant in ("first", "early") and self.round > (1 if self.variant == "first" else 2):
            return out
        h, kv = out
        x = h[:, :, : M.N]
        features = torch.cat([F.layer_norm(x.float(), (self.width,)), self.context], -1)
        if self.variant == "contrast":
            z = self.net[2](self.net[1](self.net[0](features)) * self.modulation)
        else:
            z = self.net(features)
        return torch.cat([x + z.to(x.dtype), h[:, :, M.N :]], 2), kv

    def install(self, den):
        den.blocks[5].register_forward_hook(self.apply_hidden)


class World(W.World):
    def __init__(self, seed, arm, variant=None):
        super().__init__(seed, arm)
        self.adapter = None
        if variant:
            self.adapter = ViewAdapter(self.den, variant).to(self.device)
            fitted = "paired" if variant in ("first", "early") else variant
            self.adapter.load_state_dict(B.load(path_for(seed, arm, fitted)))
            self.adapter.eval().requires_grad_(False)
            self.adapter.install(self.den)

    def generate(self, st, c, t, step, seed, *, scene=None, **kwargs):
        if self.adapter is None:
            return super().generate(st, c, t, step, seed, scene=scene, **kwargs)
        if scene is not None and self.arm == "spatial":
            assert not kwargs["advance"]
            st.bank.pos = st.xy + scene
        # Condition physical sampling and the subsequent fine pass. The standard commit
        # pass sees the finished image, as it did during collection.
        with T.autocast(self.device, self.cfg):
            self.adapter.input(step if scene is None else scene, st.p, c["prev_action"][:, t : t + 1])
        sample = M.sample

        def draw(*args, **kw):
            try:
                return sample(*args, **kw)
            finally:
                self.adapter.context = None

        try:
            with patch.object(M, "sample", draw):
                return super().generate(st, c, t, step, seed, scene=scene, **kwargs)
        finally:
            self.adapter.context = None
