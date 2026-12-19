"""Matching the original readers. Relative time basis and scaled angular comparisons are optional."""

from pathlib import Path
import sys, math, json
import torch
from torch import nn
from torch.nn import functional as F
import numpy as np

ROOT = Path(__file__).resolve().parent
RUN = ROOT / "run"
P = ROOT.parent
EYE = P / "20261219_phase4"
sys.path.insert(0, str(EYE))
import query
from fresh import gpu_check

sys.path.insert(0, str(P / "20261218_memory_in_belief"))
import memory_model as MM

SEEDS = (9123, 9124, 9125)


def save(name, obj):
    (ROOT / f"{name}.json").write_text(json.dumps(obj, indent=1, allow_nan=False) + "\n")


def config():
    gpu_check()
    torch.cuda.set_per_process_memory_fraction(0.74)
    torch.set_num_threads(1)


def timing(age):
    # Relative sinusoidal coordinates covering short and long intervals. No privileged target.
    rate = torch.exp(torch.arange(16, device=age.device) * (-math.log(2048) / 15)) * math.pi
    a = age.float()[..., None] * rate
    return torch.cat([a.sin(), a.cos()], -1)


def extra(net, variant, dk):
    net.variant = variant
    if "clock" in variant:
        net.time = nn.Linear(32, 4 * dk, bias=False)
        nn.init.zeros_(net.time.weight)


def attend(layer, q, k, v, empty, ok, code, mode):
    d = q.size(-1)
    if "norm" in layer.variant:
        q = F.normalize(q.float(), dim=-1) * math.sqrt(d)
        k = F.normalize(k.float(), dim=-1) * math.sqrt(d)
    z = (q[:, None].float() * k.float()).sum(-1) / math.sqrt(d)
    if "timeonly" in layer.variant:
        z = z * 0
    if "clock" in layer.variant:
        tt = layer.time(code).float().view(*code.shape[:-1], 4, d)
        z = z + (q[:, None].float() * tt).sum(-1) / math.sqrt(d)
    z = z.masked_fill(~ok[..., None], -torch.inf)
    soft = torch.cat([z[:, :, :2], empty.float()[:, None]], 1).softmax(1)[:, :-1]
    h = z[:, :, 2:]
    sp = F.softplus(h)
    tail = sp.flip(1).cumsum(1).flip(1) - sp
    stick = (F.logsigmoid(h) - tail).exp()
    w = torch.cat((soft, stick), 2)
    if mode == "wrong":
        idx = torch.arange(z.size(1), device=z.device)[None]
        length = ok.sum(1, keepdim=True).clamp_min(1)
        ix = (idx + length // 2) % length
        v = v[torch.arange(len(q), device=z.device)[:, None], ix]
    if mode == "deny":
        w = w * 0
    ans = (w[..., None] * v.float()).sum(1).flatten(1)
    return ans, w


class Eye(query.Ask):
    def __init__(self, variant, variable=False):
        super().__init__(True)
        extra(self, variant, 16)
        self.cue = nn.Embedding(3, 64) if variable else None

    def forward(self, x, past, mode="on", trace=False, cue=None):
        a, b, info, ok = past
        h = self.stem(x)
        scene = (h * (h @ self.query / math.sqrt(48.0)).softmax(1)[..., None]).sum(1)
        n, t = ok.shape
        q = self.request(scene)
        if self.cue is not None:
            q = q + self.cue(cue)
        k = self.address(torch.cat([a[:, :, :256], b[:, :, :256]], -1)) + self.spatial(info)
        raw = torch.cat([a, b[:, :, :256], info.to(a.dtype)], -1)
        if "focus" in self.variant:
            vp = torch.zeros_like(raw)
            vp[..., 832:881] = raw[..., 832:881]
            raw = vp
        if "balance" in self.variant:
            raw = torch.cat(
                [F.normalize(z.float(), dim=-1) * 12 for z in raw.split([256, 576, 49, 8, 256, 84], -1)], -1
            )
        v = self.content(raw)
        code = (
            timing((info[..., 19].float().masked_fill(~ok, 0) * 6.0).exp().round())
            if "clock" in self.variant
            else None
        )
        ans, w = attend(
            self, q.view(n, 4, 16), k.view(n, t, 4, 16), v.view(n, t, 4, 16), self.null(scene), ok, code, mode
        )
        res = self.send(ans)
        if "mod" in self.variant:
            h = h * (1 + res[:, None])
        elif self.variant.endswith("isolated"):
            scene = res
        else:
            scene = scene + res
        y = self.head(torch.cat([h, scene[:, None].expand_as(h)], -1))
        return (y, w) if trace else y


class Belief(nn.Module):
    def __init__(self, variant, variable=False):
        super().__init__()
        self.read = MM.Read()
        self.decoder = nn.Sequential(nn.LayerNorm(256), nn.Linear(256, 64), nn.GELU(), nn.Linear(64, 1))
        nn.init.zeros_(self.decoder[-1].weight)
        nn.init.zeros_(self.decoder[-1].bias)
        extra(self, variant, 32)
        self.cue = nn.Embedding(3, 128) if variable else None

    def forward(self, x, past, mode="on", trace=False, cue=None):
        key, val, age, ok = past
        n, t = ok.shape
        r = self.read
        q = r.q(x)
        if self.cue is not None:
            q = q + self.cue(cue)
        k = r.k(key)
        if "focus" in self.variant:
            vp = torch.zeros_like(val)
            vp[..., 1872:1921] = val[..., 1872:1921]
            val = vp
        v = r.v(val)
        code = timing(age) if "clock" in self.variant else None
        ans, w = attend(
            self, q.view(n, 4, 32), k.view(n, t, 4, 32), v.view(n, t, 4, 64), r.null(q.float()), ok, code, mode
        )
        res = r.out(ans)
        y = self.decoder(res if self.variant.endswith("isolated") else x[:, :256] + res)[:, 0]
        return (y, w, res) if trace else y


class Records:
    def __init__(self, role, eye):
        d = dict(np.load(EYE / "run" / f"metadata_{role}.npz"))
        sites = np.load(query.OLD / f"sites_{role}.npz")["rows"]
        idx = np.flatnonzero(sites[:, 1] >= 37)
        j = d["latest"][idx, None] - np.arange(37, 5, -1)[None]
        assert (j >= d["first"][idx, None]).all()
        self.games = sites[idx, 0]
        self.y = torch.tensor(d["fix"][j, 1], device="cuda").long()
        self.ix = torch.tensor(j, device="cuda").long()
        self.eye = eye
        self.act = torch.tensor(d["action"], device="cuda").long()
        self.out = torch.tensor(d["outcome"], device="cuda").float()
        self.age = torch.arange(36, 4, -1, device="cuda")[None]
        self.time = timing(self.age)
        self.flag = torch.ones(1, 32, device="cuda", dtype=torch.bool)

        def arr(path):
            return np.load(path, mmap_mode="r")

        ev = arr(EYE / "run" / f"ev_{role}.npy")
        if eye:
            stats = torch.load(EYE / "run" / "model_9123_1.pt", map_location="cpu", weights_only=True)["stats"]
            x = torch.tensor(arr(query.OLD / f"feats_{role}_full.npy")[idx], device="cuda").float()
            self.x = (x - stats[0].cuda()) / stats[1].cuda()
            self.obs = torch.tensor(ev, device="cuda")
            self.pos = torch.tensor(d["pos"], device="cuda").float()
            self.W = torch.tensor(arr(EYE / "run/W.npy"), device="cuda").float()
        else:
            self.x = torch.tensor(arr(RUN / f"q_{role}.npy")[idx], device="cuda").float()
            data = arr(RUN / f"rows_{role}.npy")
            self.key = torch.tensor(data[:, 1296:], device="cuda", dtype=torch.bfloat16)
            self.obs = torch.empty(len(data), MM.OBS, device="cuda", dtype=torch.bfloat16)
            for a in range(0, len(data), 4096):
                sl = slice(a, a + 4096)
                self.obs[sl] = torch.tensor(np.concatenate([data[sl, :1296], ev[sl, 256:]], 1), device="cuda")
        ix = 832 if eye else 1296 + 576
        assert torch.equal(self.obs[self.ix[:64]].float()[..., ix : ix + 49].argmax(-1) % 7 + 1, self.y[:64])

    def inputs(self, ids):
        j = self.ix[ids]
        a, b = self.obs[j], self.obs[j + 1]
        act = F.one_hot(self.act[j], 17)
        out = self.out[j]
        age = self.age.expand_as(j)
        ok = self.flag.expand_as(j)
        if self.eye:
            ph = (self.pos[j + 1] - self.pos[j[:, -1:] + 6]) @ self.W.T
            info = torch.cat([act, out, (age.float().log() / 6)[..., None], ph.cos(), ph.sin()], -1)
            return self.x[ids], (a.float(), b.float(), info, ok)
        keys = torch.cat([self.key[j], self.key[j + 1], act.to(a.dtype)], -1)
        rew = torch.stack([MM.symlog(out[..., 0]), out[..., 1]], -1)
        val = torch.cat([a, b, act.to(a.dtype), rew.to(a.dtype)], -1)
        return self.x[ids], (keys, val, age, ok)
