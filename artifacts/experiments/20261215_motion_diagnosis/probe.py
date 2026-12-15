"""Independent sensor-labelled diagnostic. The current bank is not queried. Active-only binary probes."""

import time
import sys
import math
from unittest.mock import patch
import numpy as np
import torch
from torch import nn
from torch.nn import functional as f
from .lib import init, OUT, save, dump, F, D, T, M, old


def register(x, y):
    idx = torch.as_tensor(old.CAM.INTERIOR, device=x.device)
    slots = idx[None] + torch.tensor(old.CAM.DELTA @ [9, 1], device=x.device)[:, None]
    z = x[:, 0].float()[:, slots] - y[:, 0].float()[:, idx][:, None]
    return (z - z.mean(2, keepdim=True)).square().mean((2, 3)).argmin(1)


class Tap:
    def __init__(self, w):
        self.w = w
        self.den = w.den

    def encode(self, x):
        # No external state, positions or commanded direction concatenated to the probe.
        with torch.autocast("cuda", enabled=False):
            x = x[:, 0, : M.N].float()
            h = f.layer_norm(x, (x.shape[-1],))
            return torch.cat([f.linear(h, self.den.out[0].weight.float()).flatten(1), h.mean(1)], 1)

    def __call__(self, i, x):
        if i == 0:
            self.hidden.append(self.encode(x))
        if self.place is None:
            return x
        return self.place(i, x)

    def after(self, mod, x, out):
        self.hidden.append(self.encode(out[0]))

    def evaluate(self, prev, mem, cache, fix, action, seed, place=None):
        self.place = place
        dev = action.device
        gen = torch.Generator(device=dev).manual_seed(seed)
        n = len(action)
        den = self.den
        p, v = (torch.randn((n, 1, *self.w.shape[i]), device=dev, generator=gen) for i in (0, 2))
        g = p.new_zeros(n, 1, *self.w.shape[1])
        ladder, e, d = M.shortcut_ladder(self.w.cfg)
        clamp = self.w.cfg["perception"]["periphery"]["tanh_clamp"]
        hs = []
        ids = []
        handles = [b.register_forward_hook(self.after) for b in den.blocks]
        try:
            for sig, tau in ladder:
                self.hidden = []
                code = torch.full_like(action, M.shortcut_code(sig, e, den.k_max))
                with T.autocast(dev, self.w.cfg):
                    o, _ = den.step((p, g, v), code, action, mem, fix, cache, place=self)
                hs.append(torch.stack(self.hidden, 1))
                ph = o[0].float().clamp(-clamp, clamp)
                vh = o[2].float().clamp(-clamp, clamp)
                ids.append(register(prev, ph))
                p = p + (ph - p) / (1 - tau) * d
                v = v + (vh - v) / (1 - tau) * d
        finally:
            for handle in handles:
                handle.remove()
        assert len(hs) == 4 and hs[0].shape[1] == 9
        return torch.stack(hs, 1), torch.stack(ids, 1), p, v


class Multi(nn.Module):
    def __init__(self, n, width):
        super().__init__()
        self.w = nn.Parameter(torch.randn(n, width, 64) / math.sqrt(width))
        self.b = nn.Parameter(torch.zeros(n, 1, 64))
        self.last = nn.Parameter(torch.randn(n, 64, 4) / 8.0)
        self.c = nn.Parameter(torch.zeros(n, 1, 4))

    def forward(self, x, action):
        y = f.gelu(torch.bmm(x, self.w) + self.b)
        logits = torch.bmm(y, self.last) + self.c
        return logits.gather(2, (action - 1).clamp(0, 3)[None, :, None].expand(len(x), -1, 1)).squeeze(-1)


def features(hidden, mem, prev):
    # independent per-layer fits, plus controls reading only memory tokens or the prior periphery
    flat = hidden.flatten(1, 2)

    def pad(z):
        return f.pad(z.flatten(1).float(), (0, flat.shape[-1] - z.flatten(1).shape[1]))

    return torch.cat((flat, pad(mem)[:, None], pad(prev)[:, None]), 1)


def net_for(feat):
    return Multi(feat.shape[1], feat.shape[2]).cuda()


class Reader:
    def __init__(self, seed):
        a = torch.load(OUT / f"probe_{seed}.pt", weights_only=True, map_location="cuda")
        self.mean = a["mean"]
        self.scale = a["scale"]
        self.net = Multi(self.mean.shape[0], self.mean.shape[-1]).cuda().eval()
        self.net.load_state_dict(a["net"])

    def __call__(self, h, mem, prev, action):
        feat = features(h, mem, prev).transpose(0, 1)
        return self.net(((feat - self.mean) / self.scale).clamp(-8, 8), action[:, 0]).sigmoid().T.contiguous()


def get(w, tap, episodes, starts, seed):
    a = F.contexts(w, episodes, starts, 40, seed)
    active = (a["a"] >= 1) & (a["a"] <= 4)
    r, t = torch.where(active[:, 8:])
    t = t + 8
    if not len(r):
        return
    prior = a["p"][r, t - 1, None].float()
    cmd = a["a"][r, t, None]
    dt = a["pos"][r, t] - a["pos"][r, t - 1]
    mem = (a["m"][r, t, None], a["rec"][r, t, None])
    ix = t[:, None] + torch.arange(-w.den.window, 0, device=w.device)
    kv = [tuple(a[f"{z}{i}"][r[:, None], ix] for z in ("k", "v")) for i in (0, 1)]
    # Time stamp must match the chunk phases. Rebase the past physical keys for a shared streaming cache time.
    # The context was constructed with an 8-slot invalid prefix. Each query below shares time index 48.
    angles = (48 - (8 + t))[:, None, None, None, None] * w.den.f_time
    kv = [(M.rope(k, angles), v) for k, v in kv]
    with patch.object(w.den.record_read, "forward", lambda x: x):
        h, s, p, v = tap.evaluate(prior, mem, dict(t=48, kv=kv), a["fix"][r, t, None], cmd, seed + 17)
    y = dt.ne(0).any(1)
    return features(h, mem[0], prior).half().cpu(), cmd[:, 0].cpu(), y.cpu(), s.cpu(), dt.cpu()


def fit(seed):
    if (OUT / f"probe_{seed}.pt").exists():
        return
    w = init(seed)
    tap = Tap(w)
    eps = [e for e in D.load_split(w.cfg)["train"] if e.T >= 40]
    rng = np.random.default_rng(151245)
    eps = [eps[i] for i in rng.choice(len(eps), 544, False)]
    starts = [int(rng.integers(e.T - 38)) for e in eps]
    tick = time.monotonic()
    data = []
    boundary = 0
    with torch.no_grad():
        for i in range(0, len(eps), 8):
            z = get(w, tap, eps[i : i + 8], starts[i : i + 8], 152000 + i)
            if z is not None:
                data.append(z)
            if i < 480 and z is not None:
                boundary += len(z[1])
            if i % 128 == 0:
                print("gathered", i, boundary, round(time.monotonic() - tick, 1), flush=True)
    # Fit groups in small batches on GPU, host features stay bounded.
    X, A, Y, cam, delta = [torch.cat(c) for c in zip(*data)]
    del data, w, tap
    X = X.transpose(0, 1)
    torch.manual_seed(8251)
    out = []
    checks = []
    means = []
    scales = []
    for start in range(0, len(X), 5):
        h = X[start : start + 5].cuda().float()
        a = A.cuda()
        y = Y.cuda().float()
        mu = h[:, :boundary].mean(1, True)
        scale = h[:, :boundary].std(1, keepdim=True).clamp_min(0.005)
        h = ((h - mu) / scale).clamp_(-8, 8)
        net = Multi(len(h), h.shape[-1]).cuda()
        opt = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.002)
        rr = torch.Generator(device="cuda").manual_seed(126)
        for i in range(400):
            ix = torch.randint(boundary, (128,), generator=rr, device="cuda")
            opt.zero_grad(set_to_none=True)
            logits = net(h[:, ix], a[ix])
            loss = f.binary_cross_entropy_with_logits(logits, y[ix].expand_as(logits))
            loss.backward()
            opt.step()
        with torch.no_grad():
            q = net(h[:, boundary:], a[boundary:]).sigmoid()
            checks.append(q.cpu())
        out.append(net.state_dict())
        means.append(mu)
        scales.append(scale)
        del h
    net = {k: torch.cat([r[k] for r in out]) for k in out[0]}
    torch.save(dict(net=net, mean=torch.cat(means), scale=torch.cat(scales)), OUT / f"probe_{seed}.tmp")
    (OUT / f"probe_{seed}.tmp").replace(OUT / f"probe_{seed}.pt")
    v = torch.cat(checks).numpy()
    save(
        OUT / f"probe_validation_{seed}.npz",
        prob=v.T,
        cmd=A[boundary:].numpy(),
        actual=delta[boundary:].numpy(),
        camera=cam[boundary:].numpy(),
    )
    rep = dict(
        seed=seed,
        n_fit=boundary,
        n_test=len(A) - boundary,
        blocked=int((~Y[:boundary]).sum()),
        episodes=[e.key for e in eps],
        seconds=time.monotonic() - tick,
        peak=torch.cuda.max_memory_allocated() / 2**30,
        accuracy=((v > 0.5) == Y[None, boundary:].numpy()).mean(1).tolist(),
    )
    dump(OUT / f"probe_{seed}.json", rep)
    print("done", rep["seconds"], rep["accuracy"], flush=True)


if __name__ == "__main__":
    fit(int(sys.argv[1]))
