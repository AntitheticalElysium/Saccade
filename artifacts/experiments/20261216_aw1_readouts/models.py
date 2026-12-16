"""Pure readouts of frozen AP1 state. Trainable action queries read visual evidence, never vice versa."""

import torch
from torch import nn
from torch.nn import functional as F


class Query(nn.Module):
    """Low-rank query-to-sequence attention. Key and value projections are folded into Q and the output."""

    def __init__(self, width, qwidth, n=95, heads=4):
        super().__init__()
        self.query = nn.Linear(qwidth, heads * width)
        self.position = nn.Linear(qwidth, heads * n)
        self.output = nn.Sequential(nn.Linear(heads * width, 128), nn.LayerNorm(128), nn.GELU())
        self.width = width
        self.heads = heads

    def forward(self, x, q):
        k = F.layer_norm(x, (self.width,))
        keys = self.query(q).view(len(x), self.heads, self.width)
        bias = self.position(q).view(len(x), self.heads, -1)
        att = (torch.bmm(keys, k.transpose(1, 2)) * (self.width**-0.5) + bias).softmax(-1)
        return self.output(torch.bmm(att, k).flatten(1))


class Readout(nn.Module):
    def __init__(self, mode, classes, motor):
        super().__init__()
        self.mode = mode
        self.motor = motor
        self.classes = classes
        self.use_b = motor or mode in ("belief", "post", "joint", "perbelief", "postcmd", "fusion")
        self.command = nn.Embedding(17, 64) if not motor and mode != "post" else None
        self.uses = "post" if mode in ("post", "postcmd") else "b"
        self.local = mode in ("perception", "perbelief", "fusion")
        self.noise = mode in ("empty", "world", "joint", "fusion")
        self.dense = motor and mode != "belief"
        if self.local:
            self.visual = nn.Linear(1304, 192)
        width = 0 if not self.use_b else 256
        width += 64 if self.command is not None else 0
        if self.noise or self.dense:
            self.key = nn.Sequential(nn.Linear(width, 128), nn.GELU())
            self.read = Query(64, 128, n=81) if mode == "direct" else Query(256, 128)
            if motor:
                self.sensory = Query(256, 128)
            width += 256 if motor else 128
        width += 192 if self.local else 0
        self.policy = nn.Sequential(
            nn.Linear(width, 256),
            nn.GELU(),
            nn.Dropout(0.1 if motor else 0.0),
            nn.Linear(256, 192),
            nn.GELU(),
            nn.Linear(192, classes * (8 if motor else 1)),
        )

    def fields(self, sub=None):
        z = [self.uses] if self.use_b else []
        if self.local:
            z += ["p", "v"]
        if self.dense:
            z += ["raw"]
        if self.mode == "direct":
            z += ["direct"]
        if self.noise:
            z += [sub or ("empty" if self.mode == "empty" else "world")]
        return z

    def forward(self, d, action=None):
        result = []
        if self.command is not None:
            result.append(self.command(action))
        if self.use_b:
            result.append(d[self.uses])
        if self.noise or self.dense:
            q = self.key(torch.cat(result, -1))
            if self.dense:
                result.append(self.sensory(d["raw"], q))
            result.append(
                self.read(
                    d["direct"] if self.mode == "direct" else (d["second"] if self.noise else d["raw"]), q
                )
            )
        if self.local:
            result.append(F.gelu(self.visual(torch.cat([d["p"].flatten(1), d["v"]], 1))))
        y = self.policy(torch.cat(result, 1))
        return y.view(len(y), 8, self.classes) if self.motor else y

    def inputs(self, d, ix, sub=None):
        values = {k: d[k].index_select(0, ix).float() for k in self.fields(sub)}
        if self.noise:
            values["second"] = values.pop(sub or ("empty" if self.mode == "empty" else "world"))
        if self.mode == "direct":
            if sub == "empty":
                values["direct"].zero_()
            if sub == "foreign":
                foreign = d["direct"].index_select(0, ix ^ 128).float()
                values["direct"] = torch.where(
                    d["swapped"].index_select(0, ix)[..., None], foreign, values["direct"]
                )
        return values
