"""Fine display readouts from the committed periphery."""

import torch
from torch import nn

from .state import GRID, SIZE


SUBDIVISIONS = 4
SLOTS = SUBDIVISIONS ** 2
CELL = SIZE // GRID


class DetailHeads(nn.Module):
    """Predict local pellet class, observed heading and the position of a bonus."""

    def __init__(self):
        super().__init__()
        self.spatial = nn.Sequential(nn.Conv2d(16, 64, 3, padding=1), nn.GELU(),
                                     nn.Conv2d(64, 64, 3, padding=1), nn.GELU())
        self.pellets = nn.Linear(64, SLOTS * 3)
        self.heading = nn.Sequential(nn.Linear(66, 96), nn.GELU(), nn.Linear(96, 4))
        self.bonus_cells = nn.Linear(64, 3)
        self.bonus_absent = nn.Sequential(nn.Flatten(1), nn.Linear(81 * 16, 96), nn.GELU(), nn.Linear(96, 1))

    def forward(self, p, player):
        x = self.spatial(p.transpose(1, 2).reshape(-1, 16, GRID, GRID)).flatten(2).transpose(1, 2)
        location = (player.nan_to_num() / CELL).clamp(0, GRID - .001)
        cell = location.long()
        local = x[torch.arange(len(x), device=x.device), cell[:, 1] * GRID + cell[:, 0]]
        heading = self.heading(torch.cat((local, location - cell), -1))
        bonus = self.bonus_cells(x)
        return self.pellets(x).reshape(len(x), GRID ** 2, SLOTS, 3), heading, torch.cat((bonus[..., 0], self.bonus_absent(p)), -1), bonus[..., 1:].sigmoid()


class HeadingMotion(nn.Sequential):
    """Fuse appearance with causal displacement in observation pixels."""

    def __init__(self):
        super().__init__(nn.Linear(7, 48), nn.GELU(), nn.Linear(48, 4))

    def forward(self, appearance, current, previous):
        valid = current.isfinite().all(-1) & previous.isfinite().all(-1)
        delta = (current - previous).nan_to_num()
        dx = (delta[:, 0] + 112).remainder(224) - 112
        delta = torch.stack((dx, delta[:, 1]), -1)
        motion = torch.where(valid[:, None], delta.clamp(-24, 24) / 8, 0)
        return super().forward(torch.cat((appearance, motion, valid[:, None]), -1))


def bonus_position(logits, offsets):
    confidence, index = logits.softmax(-1).max(-1)
    chosen = index.clamp(max=GRID ** 2 - 1)
    origin = torch.stack((chosen % GRID, chosen // GRID), -1)
    xy = CELL * (origin + offsets[torch.arange(len(offsets), device=offsets.device), chosen])
    return xy.masked_fill((index == GRID ** 2)[:, None], float('nan')), confidence
