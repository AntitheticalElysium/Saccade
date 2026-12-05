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


class GhostReader(nn.Module):
    """The four ghosts by colour (a cell or absent, and the offset in it) and the frightened ones (a heatmap on the
    8 px tile grid, and offsets) from one frame's 81 periphery tokens: a small transformer over the whole frame, an extra
    token reading absence (20261205_remake_display/ghosts.py)."""

    def __init__(self, width=96, layers=3, heads=4):
        super().__init__()
        self.inp, self.pos, self.extra = nn.Linear(16, width), nn.Parameter(torch.zeros(81, width)), nn.Parameter(torch.zeros(1, width))
        self.body = nn.TransformerEncoder(nn.TransformerEncoderLayer(width, heads, 4 * width, dropout=0., batch_first=True,
                                                                     norm_first=True), layers, enable_nested_tensor=False)
        self.cell, self.none, self.heat = nn.Linear(width, 4 * 3), nn.Linear(width, 4), nn.Linear(width, 16 * 3)

    def forward(self, p):
        """-> named logits [B, 4, 82] (cell, then absent), offsets [B, 4, 81, 2] in cells, frightened logits [B, 36, 36],
        frightened offsets [B, 2, 36, 36] in tiles."""
        B = len(p)
        h = self.body(torch.cat([self.inp(p) + self.pos, self.extra.expand(B, 1, -1)], 1))
        c = self.cell(h[:, :81]).reshape(B, 81, 4, 3)
        logits = torch.cat([c[..., 0].transpose(1, 2), self.none(h[:, 81])[..., None]], -1)
        t = self.heat(h[:, :81]).reshape(B, GRID, GRID, SUBCELLS, SUBCELLS, 3).permute(0, 5, 1, 3, 2, 4).reshape(B, 3, HEAT, HEAT)
        return logits, c[..., 1:].sigmoid().transpose(1, 2), t[:, 0], t[:, 1:].sigmoid()


def ghost_peaks(heat, offsets, threshold):
    """Frightened ghosts: tiles that are a 3 x 3 maximum above threshold, the 4 likeliest, in observation pixels."""
    pr = heat.sigmoid()
    keep = (pr == F.max_pool2d(pr[:, None], 3, 1, 1)[:, 0]) & (pr >= threshold)
    out = [[] for _ in range(len(pr))]
    for n, ty, tx in keep.nonzero().tolist():
        out[n].append((float(pr[n, ty, tx]), (tx + float(offsets[n, 0, ty, tx])) * 8, (ty + float(offsets[n, 1, ty, tx])) * 8))
    return [[(x, y) for _, x, y in sorted(o, reverse=True)[:4]] for o in out]


def ghost_read(pred, named_threshold, fright_threshold):
    """GhostReader's outputs -> the named ghosts [N, 4, 2] in observation pixels (NaN: absent, or below the threshold)
    and the frightened ones, a list per frame."""
    logits, offsets, heat, heat_offsets = pred
    pr, cell = logits.softmax(-1).max(-1)
    here = cell.clamp(max=80)
    local = offsets.gather(2, here[..., None, None].expand(-1, -1, 1, 2)).squeeze(2)
    xy = (torch.stack((here % GRID, here // GRID), -1) + local) * (SIZE / GRID)
    return xy.masked_fill(((cell == 81) | (pr < named_threshold))[..., None], float("nan")), ghost_peaks(heat, heat_offsets, fright_threshold)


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
        self.world_sha256 = saved["world_sha256"]
        self.device = torch.device(device)
        def load(net, key):                                             # the fits (20261205_state_display) load the
            if key not in saved:                                        # earlier bundles; read() needs every head
                return None
            net.load_state_dict(saved[key])
            return net.to(device).eval().requires_grad_(False)

        def value(key):
            v = saved.get(key)
            return v.to(device) if torch.is_tensor(v) else v

        self.player, self.heads = load(tracker_class()(), "player"), load(StateHeads(), "heads")
        self.threats, self.visibility = load(ThreatLocations(), "threats"), load(Visibility(), "visibility")
        self.detail, self.motion = load(DetailHeads(), "detail"), load(HeadingMotion(), "heading_motion")
        self.ghosts, self.ghost_thresholds = load(GhostReader(), "ghosts"), value("ghost_thresholds")
        self.player_threshold, self.actor_thresholds = value("player_threshold") or 0., value("actor_thresholds")
        self.location_thresholds, self.visibility_thresholds = value("location_thresholds"), value("visibility_thresholds")
        self.detail_thresholds, self.motion_threshold = value("detail_thresholds"), value("heading_motion_threshold")

    @torch.inference_mode()
    def read(self, tokens, previous=None):
        """Periphery tokens [n, 81, 16] of consecutive frames -> per frame a dict in observation pixels (288 x 288):
        pac (x, y) | None, heading (the remake's dirEnum: up, left, down, right) | None, ghosts [4 x (x, y) | None]
        (blinky, pinky, inky, clyde), frightened [(x, y)], pellets [244] bool, fruit (x, y) | None, phase, lives.
        previous: Pac-Man's (x, y) | None in the frame before the first (the heading reads his displacement)."""
        if None in (self.threats, self.visibility, self.detail, self.motion):
            raise ValueError("Reading needs the detailed bundle (display_detail.pt)")
        nan = float("nan")
        p = torch.as_tensor(np.asarray(tokens), device=self.device).float().reshape(-1, 81, 16)
        xy, pr = self.player.read(p)
        xy = xy.masked_fill((pr < self.player_threshold)[..., None], nan)
        logits, _, status = self.heads(p)
        if self.ghosts is not None:                                     # the refit (20261205_remake_display/ghosts.py)
            threat, frightened = ghost_read(self.ghosts(p), self.ghost_thresholds[:4], float(self.ghost_thresholds[4]))
        else:
            threat, conf = self.threats.read(p)
            threat = threat.masked_fill((conf < self.location_thresholds)[..., None], nan)
            scared = actor_peaks(logits, self.actor_thresholds)[:, -1]
            scared &= (self.visibility(p).sigmoid()[:, 1] >= self.visibility_thresholds[1])[:, None, None]
            frightened = [[((x + .5) * SIZE / HEAT, (y + .5) * SIZE / HEAT) for y, x in s.nonzero().tolist()] for s in scared]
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
                     frightened=frightened[i],
                     pellets=site[i].cpu().numpy(),
                     fruit=point(fruit[i].cpu().numpy()) if fruit_conf[i] >= shown else None,
                     phase=int(phase[i].argmax()), lives=int(lives[i].argmax()))
                for i in range(len(p))]
