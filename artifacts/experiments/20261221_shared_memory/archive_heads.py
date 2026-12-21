"""Phase 3's original modules in the matched upper-three-mixer replay. No writes to old experiments."""

from prepare import P, root, DEV, sys, torch, np
import torch.nn as nn
from torch.utils.checkpoint import checkpoint
import torch.nn.functional as F
from types import SimpleNamespace

sys.path.insert(0, str(P / "20261218_memory_in_belief"))
import memory_model as MM


def raw(d, ids):
    fields = []
    for a in ids:
        g, j = d.lo + int(a) // 24, int(a) % 24
        p = root(g)
        meta = np.load(p / f"meta{g}.npz")
        v = np.flatnonzero(meta["valid"][j] & ~meta["first"][j])
        before = np.stack([v - 1, v], 1)
        frame = []
        for k in ["p", "g", "fix", "v"]:
            u = np.load(p / f"{g}_{k}.npy", mmap_mode="r")[j, before].reshape(5000, 2, -1)
            if k == "fix":
                where = (u[:, :, 0].astype(int) - 1) * 7 + u[:, :, 1].astype(int) - 1
                u = np.eye(49, dtype=np.float16)[where]
            frame.append(u)
        fields.append(
            torch.from_numpy(np.concatenate(frame, 2).reshape(5000, -1)).to(DEV, dtype=torch.bfloat16)
        )
    return torch.stack(fields)


class Encounter(nn.Module):
    def __init__(self, tag):
        super().__init__()
        self.tag = tag
        self.flags = set(tag.split("+"))
        self.block = MM.Read()
        assert self.block.v.in_features == 3877
        if "only" in self.flags:
            self.block.v = nn.Linear(256, 256)
        elif "bin" in self.flags:
            previous = self.block.v
            self.block.v = nn.Linear(previous.in_features + 256, 256)
            with torch.no_grad():
                self.block.v.weight[:, : previous.in_features].copy_(previous.weight)
                self.block.v.bias.copy_(previous.bias)
        self.log = []

    def start(self, m, d, idx):
        self.keys = None
        self.values = None
        v = d.h[idx].to(DEV, dtype=torch.float)
        act = F.one_hot(d.act[idx], 17).float()
        self.keys = torch.cat([v[:, :, 3], v[:, :, 4], act], 2).bfloat16()
        self.life = d.l[idx]
        y = d.y[idx]
        if "only" in self.flags:
            self.values = F.one_hot(y, 256).bfloat16()
        else:
            facts = raw(d, idx)
            pair = torch.stack([MM.symlog(d.r[idx]), d.dead[idx].float()], 2)
            fields = [facts, act.bfloat16(), pair.bfloat16()]
            if "bin" in self.flags:
                fields.append(F.one_hot(y, 256).bfloat16())
            self.values = torch.cat(fields, 2)
        self.at = 0

    def forward(self, m, x, first, y, reward, dead, act, state, mode):
        j = int("action" in self.flags)
        start = self.at
        self.at += first.size(1)
        L = self.at
        if mode in ("deny", "base"):
            msg = (
                torch.zeros_like(x[:, :, 0])
                if mode == "base"
                else self.block.out.bias.float()[None, None].expand_as(x[:, :, 0])
            )
            return j, msg, None
        pos = torch.arange(start, L, device=x.device)[None, :, None]
        index = torch.arange(L, device=x.device)[None, None]
        older = self.life[:, start:L, None] > self.life[:, None, :L]
        legal = ((pos - index) > 5) | older
        if mode == "cut":
            legal = legal & ~older
        assert self.keys.shape[2] == self.block.k.in_features
        h = x[:, :, j].repeat_interleave(2, 1)
        h0 = x[:, :, 2].repeat_interleave(2, 1)
        # Chunk the exact original forward to bound fp64 stick-breaking workspaces.
        pieces = []
        micro = 3
        for k in range(0, len(x), micro):
            sub = slice(k, k + micro)
            s = SimpleNamespace(
                key_in=self.keys[sub, :L],
                val_in=self.values[sub, :L],
                mask=legal[sub],
                earlier=older[sub].float(),
                stats={},
                force=None,
            )
            with torch.autocast("cuda", torch.bfloat16, cache_enabled=False):
                if self.training:
                    out = checkpoint(self.block,h[sub],h0[sub],s,use_reentrant=False)
                else:
                    out = self.block(h[sub], h0[sub], s)
            pieces.append(out[:, ::2])
            if not self.training and mode == "intact":
                self.log.append(
                    torch.stack(
                        [s.stats[name].mean() for name in ("empty_soft", "empty_stick", "earlier_life")]
                    )
                )
        return j, torch.cat(pieces), None
