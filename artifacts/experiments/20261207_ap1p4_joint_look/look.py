"""The one-way pre-crop AP1 look token on shared physical window features."""
from math import sqrt

import torch
from torch import nn


class LookHead(nn.Module):
    """Read a scene token from physical windows, then score each crop's two credits.

    Joint credit learns on the same stored physical windows as the established
    eye. The shared world pass does not consume the token, and the current
    glimpse is absent from its inputs. Window and query projections train
    with the eye optimizer, including on cached teacher examples.
    """

    def __init__(self, width):
        super().__init__()
        hidden = 48
        self.stem = nn.Sequential(nn.Linear(width, hidden), nn.GELU())
        self.query = nn.Parameter(torch.randn(hidden) * .02)
        self.head = nn.Sequential(nn.Linear(2 * hidden, 96), nn.GELU(), nn.Linear(96, 2))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, windows):
        keys = self.stem(windows)
        link = (keys @ self.query / sqrt(keys.shape[-1])).softmax(-1)
        token = (link.unsqueeze(-1) * keys).sum(-2, keepdim=True)
        return self.head(torch.cat((keys, token.expand_as(keys)), -1))
