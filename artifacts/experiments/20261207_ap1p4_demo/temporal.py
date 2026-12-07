"""Display-only causal readout. The world sees the original latent and never sees a display read."""
from collections import deque
import importlib
from pathlib import Path

import torch
from torch import nn

REFIT = importlib.import_module("artifacts.experiments.20261207_ap1p4_2500.readers")
HERE = Path(__file__).resolve().parent
RUN = HERE / "run"
HISTORY = 4
FIELDS = ("pac", "heading", "ghosts", "frightened", "phase", "lives")


class Adapter(nn.Module):
    """A residual over the checkpoint's tokens, with causal spatial context for motion."""

    def __init__(self):
        super().__init__()
        self.register_buffer("scale", torch.ones(16))
        self.net = nn.Sequential(
            nn.Conv2d(HISTORY * 16, 48, 3, padding=1), nn.GELU(),
            nn.Conv2d(48, 32, 3, padding=1), nn.GELU(),
            nn.Conv2d(32, 16, 1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, history):
        last = history[:, -1]
        shaped = ((history - last[:, None]) / self.scale).clone()
        shaped[:, -1] = last / self.scale
        grid = shaped.permute(0, 1, 3, 2).reshape(-1, HISTORY * 16, 9, 9)
        residual = self.net(grid).flatten(2).transpose(1, 2).tanh()
        return last + self.scale * residual


def history_windows(tokens):
    pos = torch.arange(len(tokens))[:, None] + torch.arange(1 - HISTORY, 1)
    return tokens[pos.clamp_min(0)]


def mapped(reader, frames):
    if isinstance(reader, REFIT.RefitReader):
        return frames @ reader.matrix + reader.bias
    return frames


def read_fields(reader, raw, adjusted, fields, previous=None):
    original = reader.read(raw, previous=previous)
    adjusted_read = super(REFIT.RefitReader, reader).read(adjusted, previous=previous)
    for current, other in zip(original, adjusted_read):
        for field in fields:
            current[field] = other[field]
    return original


class OnlineReader:
    def __init__(self, base, path):
        if not isinstance(base, REFIT.RefitReader):
            raise ValueError("The temporal reader requires its associated CPU refit")
        saved = torch.load(path, map_location="cpu", weights_only=True)
        if saved["world_sha256"] != base.world_sha256 or saved["reader_sha256"] != base.bundle_sha256:
            raise ValueError("The adapter was fitted to a different world or reader")
        self.base = base
        self.fields = saved.get("fields", FIELDS)
        self.frames = saved.get("frames", HISTORY)
        self.adapter = Adapter().eval().requires_grad_(False)
        self.adapter.load_state_dict(saved["adapter"])
        self.window = deque(maxlen=HISTORY)

    def reset(self):
        self.window.clear()

    @torch.inference_mode()
    def step(self, tokens, previous=None):
        z = mapped(self.base, torch.as_tensor(tokens).float())
        if not self.window:
            self.window.extend([z] * (HISTORY - 1))
        self.window.append(z)
        history = torch.stack(tuple(self.window))[None] if self.frames == HISTORY else z.expand(1, HISTORY, -1, -1)
        fused = self.adapter(history)
        return read_fields(self.base, tokens[None], fused, self.fields, previous)[0]
