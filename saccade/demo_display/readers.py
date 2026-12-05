"""What the display reads off one committed 9 x 9 periphery: frozen heads fitted on real frames' tokens
(20261205_state_display), never fed back to the world."""

from functools import cache
import importlib
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .detail import DetailHeads, HeadingMotion, bonus_position
from .state import GRID, PHASES, SIZE


EXPERIMENTS = Path(__file__).resolve().parents[2] / "artifacts" / "experiments"
ARCHIVE = EXPERIMENTS / "20261204_ap1_pacman_v2" / "run" / "diagnose"
V2_WORLD = ARCHIVE.parent / "world" / "ckpt_10.pt"
ACTORS = ("ember", "rose", "tide", "gold", "vulnerable")                 # blinky, pinky, inky, clyde, frightened
SUBCELLS = 4
HEAT = GRID * SUBCELLS
LIVES = 8


@cache
def tracker_class():
    return importlib.import_module("artifacts.experiments.20261204_ap1p_world_test.diagnose").Tracker


@cache
def pellet_sites():
    """The judge's 244 pellet sites (240 dots row by row, then 4 energizers) as detail-head (cell, slot) indices."""
    J = importlib.import_module("artifacts.experiments.20261204_ap1p_world_test.judge")
    rc = J.PELLETS * J.TILE + np.array([J.SPOT[0], J.PAD + J.SPOT[1]])
    cell, fine = rc // 32, (rc % 32) // (32 // SUBCELLS)
    return torch.as_tensor(cell[:, 0] * GRID + cell[:, 1]), torch.as_tensor(fine[:, 0] * SUBCELLS + fine[:, 1]), len(J.DOTS)


class StateHeads(nn.Module):
    def __init__(self):
        super().__init__()
        self.local = nn.Sequential(nn.Conv2d(16, 48, 3, padding=1), nn.GELU(),
                                   nn.Conv2d(48, 48, 3, padding=1), nn.GELU())
        self.actors = nn.Conv2d(48, len(ACTORS) * SUBCELLS ** 2, 1)
        self.field = nn.Conv2d(48, 2, 1)
        self.status = nn.Sequential(nn.LayerNorm(81 * 16), nn.Linear(81 * 16, 128), nn.GELU(),
                                    nn.Linear(128, len(PHASES) + LIVES))

    def forward(self, p):
        spatial = self.local(p.transpose(1, 2).reshape(-1, 16, GRID, GRID))
        return F.pixel_shuffle(self.actors(spatial), SUBCELLS), self.field(spatial), self.status(p.flatten(1))


class ThreatLocations(nn.Module):
    """One categorical position or absence per identifiable threat, with a subcell offset."""

    def __init__(self):
        super().__init__()
        kinds = len(ACTORS) - 1
        self.position = nn.Embedding(81, 24)
        self.local = nn.Sequential(nn.Linear(9 * 16 + 24, 128), nn.GELU(), nn.Linear(128, 128),
                                   nn.GELU(), nn.Linear(128, kinds * 3))
        self.absent = nn.Sequential(nn.Linear(81 * 16, 96), nn.GELU(), nn.Linear(96, kinds))

    def forward(self, p):
        patches = F.unfold(p.transpose(1, 2).reshape(-1, 16, GRID, GRID), 3, padding=1).transpose(1, 2)
        hits = self.local(torch.cat((patches, self.position.weight.expand(len(p), -1, -1)), -1))
        hits = hits.reshape(len(p), 81, len(ACTORS) - 1, 3).transpose(1, 2)
        return torch.cat((hits[..., 0], self.absent(p.flatten(1))[..., None]), -1), hits[..., 1:].sigmoid()

    def read(self, p):
        logits, offsets = self(p)
        pr, cell = logits.softmax(-1).max(-1)
        here = cell.clamp(max=80)
        base = torch.stack((here % GRID, here // GRID), -1)
        local = offsets.gather(-2, here[..., None, None].expand(-1, -1, 1, 2)).squeeze(-2)
        xy = (base + local) * (SIZE / GRID)
        return xy.masked_fill((cell == 81)[..., None], float("nan")), pr


class Visibility(nn.Sequential):
    """Read presence separately from the position of a visible object."""

    def __init__(self):
        super().__init__(nn.Flatten(1), nn.Linear(81 * 16, 128), nn.GELU(), nn.Linear(128, 2))


def actor_peaks(logits, thresholds):
    """Single position for identified actors, with multiple local peaks for an unidentifiable mode."""
    probability = logits.sigmoid()
    maxima = F.max_pool2d(probability, 3, stride=1, padding=1)
    accepted = (probability == maxima) & (probability >= thresholds[None, :, None, None])
    accepted[:, :-1] &= probability[:, :-1] == probability[:, :-1].amax((-1, -2), keepdim=True)
    return accepted


class StateReader:
    def __init__(self, path, device="cpu"):
        saved = torch.load(path, map_location="cpu", weights_only=True)
        if "detail" not in saved or "threats" not in saved or "heading_motion" not in saved:
            raise ValueError("The remake display needs the detailed reader bundle (display_detail.pt)")
        self.world_sha256 = saved["world_sha256"]
        self.device = torch.device(device)
        def load(net, key):
            net.load_state_dict(saved[key])
            return net.to(device).eval().requires_grad_(False)

        self.player = load(tracker_class()(), "player")
        self.heads = load(StateHeads(), "heads")
        self.threats = load(ThreatLocations(), "threats")
        self.visibility = load(Visibility(), "visibility")
        self.detail = load(DetailHeads(), "detail")
        self.motion = load(HeadingMotion(), "heading_motion")
        self.player_threshold = saved["player_threshold"]
        self.actor_thresholds = saved["actor_thresholds"].to(device)
        self.location_thresholds = saved["location_thresholds"].to(device)
        self.visibility_thresholds = saved["visibility_thresholds"].to(device)
        self.detail_thresholds = saved["detail_thresholds"]
        self.motion_threshold = saved["heading_motion_threshold"]

    @torch.inference_mode()
    def read(self, tokens, previous=None):
        """Periphery tokens [n, 81, 16] of consecutive frames -> per frame a dict in observation pixels (288 x 288):
        pac (x, y) | None, heading (the remake's dirEnum: up, left, down, right) | None, ghosts [4 x (x, y) | None]
        (blinky, pinky, inky, clyde), frightened [(x, y)], pellets [244] bool, fruit (x, y) | None, phase, lives.
        previous: Pac-Man's (x, y) | None in the frame before the first (the heading reads his displacement)."""
        nan = float("nan")
        p = torch.as_tensor(np.asarray(tokens), device=self.device).float().reshape(-1, 81, 16)
        xy, pr = self.player.read(p)
        xy = xy.masked_fill((pr < self.player_threshold)[..., None], nan)
        threat, conf = self.threats.read(p)
        threat = threat.masked_fill((conf < self.location_thresholds)[..., None], nan)
        logits, _, status = self.heads(p)
        scared = actor_peaks(logits, self.actor_thresholds)[:, -1]
        scared &= (self.visibility(p).sigmoid()[:, 1] >= self.visibility_thresholds[1])[:, None, None]
        pellets, appearance, bonus, offsets = self.detail(p, xy)
        before = torch.tensor([previous if previous is not None else (nan, nan)], device=self.device, dtype=xy.dtype)
        heading = self.motion(appearance, xy, torch.cat((before, xy[:-1]), 0)).softmax(-1)
        tiny, power, _, shown = self.detail_thresholds
        cell, slot, dots = pellet_sites()
        conf_class, cls = pellets.softmax(-1).max(-1)
        cls, conf_class = cls[:, cell, slot], conf_class[:, cell, slot]
        site = torch.cat(((cls[:, :dots] == 1) & (conf_class[:, :dots] >= tiny),
                          (cls[:, dots:] == 2) & (conf_class[:, dots:] >= power)), 1)
        fruit, fruit_conf = bonus_position(bonus, offsets)
        phase, lives = status.split((len(PHASES), LIVES), -1)
        point = lambda v: None if not np.isfinite(v).all() else (float(v[0]), float(v[1]))
        return [dict(pac=point(xy[i].cpu().numpy()),
                     heading=int(heading[i].argmax()) if heading[i].max() >= self.motion_threshold and xy[i].isfinite().all() else None,
                     ghosts=[point(threat[i, k].cpu().numpy()) for k in range(4)],
                     frightened=[((x + .5) * SIZE / HEAT, (y + .5) * SIZE / HEAT) for y, x in scared[i].nonzero().tolist()],
                     pellets=site[i].cpu().numpy(),
                     fruit=point(fruit[i].cpu().numpy()) if fruit_conf[i] >= shown else None,
                     phase=int(phase[i].argmax()), lives=int(lives[i].argmax()))
                for i in range(len(p))]
