"""AP1-P4 in a dream (PLAN.md 1, dreams), for the evaluators and the demo until v4 is judged: saccade's WorldSession on
its denoiser-only record path (the one v3 used), with that record written as the training law writes it.
- Each committed frame is drawn once at the context signal level (Dreamer 4's tau_ctx): the cache reads that draw.
- The denoiser's record reads x + c / (1 - s_ctx) (drawn - x) with the same draw: amplitude c = 1/16.
- Mamba reads the clean record.
saccade's load_world refuses this corpus, so a v4 checkpoint cannot be dreamed with the clean-record law by mistake."""
import contextlib
import importlib

import torch

from saccade import model as M
from artifacts.pacman_display import world as W

CR = importlib.import_module("artifacts.experiments.20261206_ap1_pacman_v4.capped_record")


class Draw(tuple):
    """The committed context draw (what attention and the cache read). Sliced [:2], which in world.py only the
    denoiser record's input does, it gives that record's write instead: x + scale (drawn - x)."""

    def __new__(cls, drawn, clean, scale):
        out = super().__new__(cls, drawn)
        out.write = CR.capped(clean, drawn, scale)
        return out

    def __getitem__(self, i):
        if isinstance(i, slice) and i == slice(None, 2):
            return self.write
        return super().__getitem__(i)


@contextlib.contextmanager
def capped_draws(cfg):
    scale = cfg["record"]["denoiser_noise"] / (1 - cfg["edm"]["shortcut"]["context_signal"] / cfg["edm"]["shortcut"]["k_max"])
    original = M.context_noise
    M.context_noise = lambda parts, tau, gen=None: Draw(original(parts, tau, gen), parts, scale)
    try:
        yield
    finally:
        M.context_noise = original


class Session(W.WorldSession):
    def __init__(self, model, cfg, *args):
        cfg = {**cfg, "record": {**cfg["record"], "noisy_denoiser": True}}   # saccade's denoiser-only record path
        with capped_draws(cfg):
            super().__init__(model, cfg, *args)

    def step(self, command):
        with capped_draws(self.cfg):
            return super().step(command)


def load(path, device):
    """saccade's load_world for an AP1-P4 checkpoint (its corpus check names v2 and v3)."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    cfg = checkpoint["cfg"]
    assert cfg["data"]["corpus"] == "artifacts/pacman_support_v4" and "denoiser_noise" in cfg["record"], "not AP1-P4"
    model = M.M0(cfg).to(device).eval().requires_grad_(False)
    model.load_state_dict(checkpoint["model"])
    if device.type == "cpu":                                             # load_world's CPU path (Mamba-3's reference)
        ref = importlib.import_module("artifacts.experiments.20261119_increment_localization.localize")
        for mixer in model.belief.mixers:
            mixer.forward = W.MethodType(ref.mamba3_cpu, mixer)
    return model, cfg
