"""One-way queries over a calibrated spatial field. No labels for relevant positions or novelty."""

from .core import OLD, torch, np, restore
import torch.nn as nn
import torch.nn.functional as F


def block(a, b):
    return nn.Sequential(nn.Linear(a, b), nn.LayerNorm(b), nn.SiLU())


def emp():
    q = restore("camera")
    acts = np.load(OLD.PAST / "train_target.npy").flatten()
    dy = np.load(OLD.PAST / "train_movement.npy").reshape(-1, 2)
    dist = np.zeros((17, len(q["steps"])))
    np.add.at(dist, (acts, (dy[:, None, :] == q["steps"]).all(-1).argmax(1)), 1)
    dist = (dist + 0.5) / (dist.sum(1, keepdims=True) + 0.5 * dist.shape[1])
    return q, torch.tensor(dist).float()


class Field(nn.Module):
    def __init__(self, source):
        super().__init__()
        self.source = source
        q, p = emp()
        xy = q["delta"]
        phase = xy @ q["freq"].T

        def reg(k, t):
            return self.register_buffer(k, torch.as_tensor(t))

        reg("coord", xy)
        reg("phase", np.c_[np.cos(phase), np.sin(phase)].astype("f"))
        idx = (xy[:, None] == q["offset"]).all(-1)
        reg("vis", idx.any(1))
        reg("slot", q["cells"][idx.argmax(-1)])
        flip = np.argsort(np.arange(len(xy))[::-1])
        assert np.array_equal(xy[flip], -xy)
        reg("flip", flip.copy())
        reg("mu", p)
        reg("motion", q["steps"].astype("f"))
        theta = q["steps"] @ q["freq"].T
        reg("wave", np.c_[np.cos(theta), np.sin(theta)].astype("f"))
        self.actions = nn.Embedding(18, 24)
        self.sight = block(81 * 16 + 9 * 64 + 8 + 2, 128)
        self.record = block(81 * 16, 64)
        self.body = block(256 + 128 + 64 + 8 * 24, 192)
        self.vision = nn.Linear(16, 32)
        self.episode = nn.Linear(16, 32)
        self.bank = nn.Linear(64, 32)
        self.token = block(32 * 2 + 3, 48)
        self.project = nn.Linear(48, 32)

    def memory_key(self):
        return self.source if self.source != "sight" else None

    def fields(self):
        keys = ["p", "v", "g", "b", "fix", "rec", "past"]
        if self.source != "sight":
            keys += [self.source, self.clock()]
        return keys

    def clock(self):
        return dict(first="first_time", new="new_time").get(self.source, "old_time")

    def forward(self, d, i, control="full"):
        p = d["p"][i].float()
        x = self.sight(torch.cat([p.flatten(1)] + [d[k][i].float().flatten(1) for k in ("g", "v", "fix")], 1))
        z = self.body(
            torch.cat(
                [
                    x,
                    d["b"][i].float(),
                    self.record(d["rec"][i].float().flatten(1)),
                    self.actions(d["past"][i].long().clamp_min(0)).flatten(1),
                ],
                1,
            )
        )
        v = self.vis[None, :, None].expand(len(i), -1, -1)
        sight = self.vision(p[:, self.slot]) * v
        old = torch.zeros_like(v)
        age = v.float() * 0.0
        recalled = torch.zeros_like(sight)
        if self.source != "sight" and control != "empty":
            at = d[self.clock()][i]
            a = d[self.source][i].float()
            if control == "wrong":
                a = a[:, self.flip]
                at = at[:, self.flip]
            old = (at >= 0)[..., None]
            if control == "screen":
                old = old & v
            if control == "hidden":
                old = old & ~v
            age = (d["t"][i, None] - at.long()).clamp_min(0).float().log1p()[..., None] / 5
            if control == "swap":
                use = old & old[:, self.flip]
                a = torch.where(use, a[:, self.flip], a)
            if self.source == "store":
                recalled = self.bank(F.layer_norm(a, (64,)))
            else:
                recalled = self.episode(a)
            recalled = recalled * old
            if control == "blank":
                recalled = recalled * 0
        tok = self.token(torch.cat([sight, recalled, v.float(), old.float(), old * age], -1))
        return z, self.project(tok), tok, (v | old).squeeze(-1)

    def phase0(self, n, p):
        z = self.phase.new_zeros(n, p, self.phase.shape[1])
        z[:, :, : self.phase.shape[1] // 2] = 1
        return z

    def turn(self, w, u):
        a, b = w.chunk(2, -1)
        c, d = u.chunk(2, -1)
        return torch.cat([a * c - b * d, b * c + a * d], -1)


class Sweep(nn.Module):
    def __init__(self, source, mode="fixed"):
        super().__init__()
        self.field = Field(source)
        self.mode = mode
        self.init = block(192, 128)
        self.intent = block(128 + 24, 128)
        self.ask = nn.Linear(128, 3 * (32 + 64))
        self.gate = nn.Linear(128, 3)
        self.combine = block(3 * 48 + 128, 128)
        self.cell = nn.GRUCell(128, 128)
        self.movement = nn.Sequential(block(256, 96), nn.Linear(96, 5))
        self.score = nn.Sequential(block(256, 128), nn.Dropout(0.1), nn.Linear(128, 1))

    def forward(self, d, i, plans, control="full", detail=False):
        field = self.field
        z, keys, values, valid = field(d, i, control)
        B, N, H = plans.shape
        start = self.init(z)[:, None].expand(-1, N, -1)
        h = start.contiguous()
        phase = field.phase0(B, N)
        tx = field.actions(plans)
        pred = []
        move = []
        maps = []
        for j in range(H):
            x = self.intent(torch.cat([start if self.mode == "parallel" else h, tx[:, :, j]], -1))
            c, r = self.ask(x).unflatten(-1, (3, 96)).split((32, 64), -1)
            # Steering the learned keys through the earlier movement forecast.
            rel = r if self.mode == "none" else field.turn(r, phase[:, :, None])
            q = c.flatten(1, 2) @ keys.transpose(1, 2) / (32**0.5)
            spatial = (rel.flatten(1, 2) @ field.phase.T) / (32**0.5)
            logits = (q + spatial).masked_fill(~valid[:, None], -torch.inf)
            a = torch.cat([logits, self.gate(x).reshape(B, -1, 1)], -1).softmax(-1)[..., :-1]
            seen = (a @ values).reshape(B, N, -1)
            inp = self.combine(torch.cat([x, seen], -1))
            h = self.cell(inp.flatten(0, 1), h.flatten(0, 1)).view(B, N, -1)
            state = torch.cat([inp, h], -1)
            step = self.movement(state) + field.mu[plans[:, :, j]].log()
            move.append(step)
            pred.append(self.score(state).squeeze(-1))
            if detail:
                maps.append(a.reshape(B, N, 3, -1))
            dist = step.softmax(-1)
            if self.mode == "map":
                delta = field.wave[dist.argmax(-1)]
            elif self.mode == "meanphase":
                raw = dist @ field.motion
                theta = raw @ self.freq_for_intervention.T
                delta = torch.cat([theta.cos(), theta.sin()], -1)
            elif self.mode == "unit":
                c0, d0 = (dist @ field.wave).chunk(2, -1)
                a0 = (c0.square() + d0.square()).sqrt().clamp_min(1e-8)
                delta = torch.cat([c0 / a0, d0 / a0], -1)
            elif self.mode in ("forecast", "forecast_detach"):
                delta = (dist.detach() if self.mode == "forecast_detach" else dist) @ field.wave
            else:
                delta = field.wave[field.mu[plans[:, :, j]].argmax(-1)]
            phase = field.turn(phase, delta)
        r = torch.stack(pred, 2)
        total = (r * 0.997 ** torch.arange(H, device=i.device)).sum(-1)
        return total, r, torch.stack(move, 2), torch.stack(maps, 2) if detail else None
