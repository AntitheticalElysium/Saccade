"""One global optional request for the look token. Fit and evaluate on the previous all-look archive."""

import time, sys, json
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from copy import deepcopy
from fresh import ROOT, RUN, gpu_check
from traces import OLD
from saccade.gaze_rollout import LookHead

SEEDS = (9123, 9124, 9125)
DEV = "cpu" if "--cpu" in sys.argv else "cuda"
if DEV == "cpu":
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)


def guard():
    if DEV == "cuda":
        gpu_check()


def array(role, key):
    return np.load(OLD / f"cached_{role}/{key}.npy", mmap_mode="r")


class Tape:
    def __init__(self, role, normal=None):
        meta = dict(np.load(RUN / f"metadata_{role}.npz"))

        def to(x):
            return torch.tensor(x, device=DEV)

        self.rows = np.load(OLD / f"sites_{role}.npz")["rows"]
        self.x = to(np.load(OLD / f"feats_{role}_full.npy", mmap_mode="r"))
        self.a = to(meta["action"]).long()
        self.out = to(meta["outcome"]).float()
        self.pos = to(meta["pos"]).float()
        self.W = to(np.load(RUN / "W.npy")).float()
        self.first = to(meta["first"])
        self.end = to(meta["latest"])
        self.ev = to(np.load(RUN / f"ev_{role}.npy", mmap_mode="r"))
        assert torch.equal(self.end - self.first, to(self.rows[:, 1]))
        y = to(np.stack([array(role, "multi")[:, :, 0], array(role, "visual")], -1)).float()
        y = y - y.mean(1, keepdim=True)
        if normal is None:
            std, avg = torch.std_mean(self.x.float(), (0, 1), unbiased=False)
            normal = avg, std.clamp_min(0.02), y.square().mean((0, 1)).sqrt().clamp_min(0.00001)
        self.stats = normal
        self.y = y / normal[2]
        assert torch.isfinite(self.y).all()

    def rows_for(self, ix):
        return (self.x[ix].float() - self.stats[0]) / self.stats[1]

    def history(self, ix):
        t = self.end[ix, None]
        start = self.first[ix, None]
        n = t - start - 5
        j = torch.arange(250, device=DEV)[None]
        use = j < n
        r = (j + start).minimum(t - 6)
        a = self.ev[r].float()
        b = self.ev[r + 1].float()
        info = torch.cat(
            [F.one_hot(self.a[r], 17), self.out[r], ((t - 1 - r).float().log() / 6)[..., None]], -1
        )
        ph = (self.pos[r + 1] - self.pos[t]) @ self.W.T
        feat = torch.cat([info, ph.cos(), ph.sin()], -1)
        return a, b, feat, use


class Ask(LookHead):
    def __init__(self, extra):
        super().__init__(512)
        self.extra = extra
        if extra:
            self.request = nn.Sequential(nn.LayerNorm(48), nn.Linear(48, 64))
            self.address = nn.Sequential(nn.LayerNorm(512), nn.Linear(512, 64))
            self.spatial = nn.Linear(84, 64)
            self.content = nn.Linear(889 + 256 + 84, 64)
            self.null = nn.Linear(48, 2)
            self.send = nn.Linear(64, 48, bias=False)
            nn.init.zeros_(self.send.weight)

    def forward(self, x, past=None, mode="on", trace=False):
        h = self.stem(x)
        p = (h @ self.query / (48**0.5)).softmax(1)
        scene = (h * p[..., None]).sum(1)
        m = scene.new_zeros(len(x), 4)
        if self.extra and mode != "deny":
            a, b, info, use = past
            n, t = use.shape
            with torch.autocast("cuda", torch.bfloat16, enabled=DEV == "cuda"):
                q = self.request(scene).view(n, 4, 16)
                k = (self.address(torch.cat([a[:, :, :256], b[:, :, :256]], -1)) + self.spatial(info)).view(
                    n, t, 4, 16
                )
                v = self.content(torch.cat([a, b[:, :, :256], info.to(a.dtype)], -1)).view(n, t, 4, 16)
            logits = (q[:, None].float() * k.float()).sum(-1) / 4.0
            logits = logits.masked_fill(~use[..., None], -torch.inf)
            soft = torch.cat([logits[:, :, :2], self.null(scene)[:, None]], 1).softmax(1)[:, :-1]
            z = logits[:, :, 2:]
            sp = F.softplus(z)
            tail = sp.flip(1).cumsum(1).flip(1) - sp
            stick = (F.logsigmoid(z) - tail).exp()
            w = torch.cat([soft, stick], 2)
            if mode == "wrong":
                j = torch.arange(t, device=x.device)[None]
                idx = (j + use.sum(1, keepdim=True) // 2) % use.sum(1, keepdim=True).clamp_min(1)
                v = v[torch.arange(n, device=x.device)[:, None], idx]
            m = w.sum(1)
            if trace:
                assert (w[~use] == 0).all() and m.max() <= 1.0002
            ans = (w[..., None] * v.float()).sum(1).flatten(1)
            scene = scene + self.send(ans)
        y = self.head(torch.cat([h, scene[:, None].expand_as(h)], -1))
        return (y, m) if trace else y


def fit(seed, use, tr, val, smoke):
    torch.manual_seed(seed)
    n = Ask(use).to(DEV)
    opt = torch.optim.AdamW(n.parameters(), lr=0.001, weight_decay=0.05)
    gen = torch.Generator().manual_seed(seed + 1118)

    def loss(d, idx):
        x = d.rows_for(idx)
        y = n(x, d.history(idx) if use else None)
        return (y - y.mean(1, keepdim=True) - d.y[idx]).square().mean()

    best = np.inf
    hist = []
    count = 384 if smoke else len(tr.rows)
    for epoch in range(2 if smoke else 24):
        guard()
        values = []
        for idx in torch.randperm(count, generator=gen).to(DEV).split(64):
            opt.zero_grad(set_to_none=True)
            v = loss(tr, idx)
            v.backward()
            torch.nn.utils.clip_grad_norm_(n.parameters(), 1, error_if_nonfinite=True)
            opt.step()
            values.append(v.detach())
        with torch.no_grad():
            ix = torch.arange(128 if smoke else len(val.rows), device=DEV)
            err = sum(len(j) * float(loss(val, j)) for j in ix.split(64)) / len(ix)
            hist.append([epoch + 1, float(torch.stack(values).mean()), err])
            if err < best:
                best = err
                state = deepcopy(n.state_dict())
                at = epoch
        if epoch - at >= 5:
            break
    n.load_state_dict(state)
    if use:
        with torch.no_grad():
            ix = torch.arange(20, device=DEV)
            past = val.history(ix)
            y, _ = n(val.rows_for(ix), past, trace=True)
            pert = [torch.where(past[-1][..., None], q, torch.randn_like(q) * 50) for q in past[:-1]]
            y1 = n(val.rows_for(ix), (*pert, past[-1]))
            assert torch.equal(y, y1)
    return dict(state=state, seed=seed, extra=use, hist=hist, at=at + 1, stats=tr.stats)


def main():
    guard()
    if DEV == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.43)
    smoke = "--smoke" in sys.argv
    tic = time.monotonic()
    tr = Tape("train")
    val = Tape("valid", tr.stats)
    assert not set(tr.rows[:, 0]) & set(val.rows[:, 0])
    hist = {}
    for seed in SEEDS[:1] if smoke else SEEDS:
        for use in [True, False]:
            name = f"model_{seed}_{int(use)}"
            path = RUN / f"{name}.pt"
            if not smoke and path.exists():
                state = torch.load(path, map_location=DEV, weights_only=True)
            else:
                state = fit(seed, use, tr, val, smoke)
                if not smoke:
                    torch.save(state, path)
            hist[name] = dict(at=state["at"], history=state["hist"])
            print(
                name,
                state["hist"][state["at"] - 1],
                round(time.monotonic() - tic, 2),
                int(torch.cuda.max_memory_allocated() / 2**20),
                flush=True,
            )
    if smoke:
        return
    norm = tr.stats
    del tr, val
    (ROOT / "fits.json").write_text(json.dumps(hist, indent=1) + "\n")
    d = Tape("dev", norm)
    out = {}
    with torch.no_grad():
        for seed in SEEDS:
            guard()
            for use in [True, False]:
                net = Ask(use).to(DEV)
                net.load_state_dict(
                    torch.load(RUN / f"model_{seed}_{int(use)}.pt", map_location=DEV, weights_only=True)[
                        "state"
                    ]
                )
                for mode in ["on", "deny", "wrong"] if use else ["matched"]:
                    vals = []
                    mass = []
                    for ix in torch.arange(len(d.rows), device=DEV).split(64):
                        y, w = net(d.rows_for(ix), d.history(ix) if use else None, mode, True)
                        vals.append((y.sum(2) / 0.125).softmax(1))
                        mass.append(w)
                    out[mode + str(seed)] = torch.cat(vals).cpu().numpy()
                    if mode == "on":
                        out["weight" + str(seed)] = torch.cat(mass).cpu().numpy()
            print("eval", seed, round(time.monotonic() - tic, 1))
    np.savez_compressed(ROOT / "policies.npz", **out)


if __name__ == "__main__":
    main()
