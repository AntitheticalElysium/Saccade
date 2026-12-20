"""Diagnostic calibration of a *frozen* belief. Causal life prefixes. Only reward prediction trains it."""

from outcomes import torch, np, R, D, P, sys, json, model
from torch import nn
from torch.nn import functional as F
from pathlib import Path
import math, time


def loader(world, dev):
    h = []
    ys = []
    ls = []
    ref = []
    for g in range(28, 41):
        data = np.load(D / f"meta{g}.npz")
        ok = data["valid"] & ~data["first"]
        hist = torch.from_numpy(np.load(R / "run" / f"state_{g}.npy", mmap_mode="c"))
        y = torch.tensor(data["reward"][ok].reshape(24, 5000))
        life = torch.tensor(data["life"][ok].reshape(24, 5000)).long()
        assert (life[:, 0] == 1).all() and ((life[:, 1:] - life[:, :-1]) >= 0).all()
        h.append(hist)
        ys.append(world.bin_of(y.to(dev)).cpu())
        ls.append(life - 1)
        ref.append(np.load(R / "run" / f"scores_{g}_control.npz")["control"][ok, 0].reshape(24, 5000))
    return torch.cat(h).to(dev), torch.cat(ys).to(dev), torch.cat(ls).to(dev), np.concatenate(ref)


def memory(q, k, y, l, mode):
    # Exact factorization of softmax-positive feature attention over *complete* past lives.
    b, t, f = k.shape
    if mode == "none":
        return q.new_zeros((b, t, 256))
    if mode == "pooled":
        k = torch.ones_like(k[:, :, :1])
        q = torch.ones_like(q[:, :, :1])
        f = 1
    n = int(l.max()) + 1
    lane = torch.arange(b, device=k.device)[:, None]
    index = l + lane * n
    v = k.new_zeros(b * n * 256, f).index_add(0, (index * 256 + y).flatten(), k.reshape(-1, f))
    a = v.reshape(b, n, 256, f).cumsum(1)
    a = torch.cat([torch.zeros_like(a[:, :1]), a[:, :-1]], 1)
    if mode == "wrong":
        a = a.roll(1, 0)
    # Per-life totals. Gather each of the positive heads to avoid a [B,T,256,F] allocation.
    s = sum(a[:, :, :, j][lane, l] * q[:, :, j, None] for j in range(f))
    return s / s.sum(-1, keepdims=True).clamp_min(1.0e-6)


class Correction(nn.Module):
    def __init__(self):
        super().__init__()
        self.n = nn.LayerNorm(256)
        self.key = nn.Linear(256, 8)
        self.query = nn.Linear(256, 8)
        self.query.load_state_dict(self.key.state_dict())
        self.read = nn.Sequential(nn.Linear(512, 96), nn.SiLU(), nn.Linear(96, 256))
        nn.init.zeros_(self.read[-1].weight)
        nn.init.zeros_(self.read[-1].bias)

    def forward(self, h, y, l, arm, deny=False, other=False):
        x = self.n(h)
        q = self.query(x).softmax(-1)
        k = self.key(x).softmax(-1)
        u = memory(q, k, y, l, arm)
        if other:
            u = u.roll(1, 0)
        if deny:
            u = u * 0
        return self.read(torch.cat([x, 16 * ((u + 1.0e-9).sqrt() - math.sqrt(1.0e-9))], -1))


def runcheck(device):
    torch.manual_seed(8142)
    length = 23
    l = torch.arange(length, device=device)[None].expand(3, -1) // 4
    y = torch.randint(256, l.shape, device=device)
    q, k = [torch.randn(3, length, 8, device=device, requires_grad=True).softmax(2) for i in range(2)]
    a = memory(q, k, y, l, "address")
    w = (q @ k.transpose(1, 2)) * (l[:, :, None] > l[:, None, :])
    exact = (w / w.sum(2, keepdims=True).clamp_min(1.0e-6)) @ F.one_hot(y, 256).float()
    torch.testing.assert_close(a, exact, atol=1e-6, rtol=1e-6)
    u = torch.randn_like(a)
    err = []
    for left, right in zip(
        torch.autograd.grad((a * u).sum(), [q, k]), torch.autograd.grad((exact * u).sum(), [q, k])
    ):
        err.append((left - right).abs().max().item())
        torch.testing.assert_close(left, right, atol=1.0e-5, rtol=1.0e-5)
    alt = y.clone()
    alt[:, 8:] = torch.roll(alt[:, 8:], 1, 1)
    b = memory(q, k, alt, l, "address")
    assert torch.equal(a[:, :12], b[:, :12])
    print("check", err, flush=True)
    return err


def train():
    sys.path.insert(0, str(P / "20261220_aw1_campaign"))
    from net import guard, setup, DEV

    setup()
    checks = runcheck(DEV)
    m = model("control", DEV).outcome
    H, Y, L, ref = loader(m, DEV)
    base = m.reward
    tic = time.monotonic()
    # Common pressure. No curriculum, selecting milestones or testing before the end.
    allmetrics = {}
    p = R / "run"
    for seed in (3231, 3232, 3233):
        for arm in ("none", "pooled", "address"):
            name = f"{arm}_{seed}"
            if (p / (name + ".npz")).is_file():
                continue
            torch.manual_seed(seed)
            sel = Correction().to(DEV)
            opt = torch.optim.AdamW(sel.parameters(), lr=0.002, weight_decay=0.01)
            rng = np.random.default_rng(seed)
            losses = []
            for epoch in range(12):
                guard()
                total = torch.tensor(0.0, device=DEV)
                for ids in np.split(rng.permutation(216), 36):
                    h, y, l = H[ids].float(), Y[ids], L[ids]
                    logits = base(h) + sel(h, y, l, arm)
                    loss = F.cross_entropy(logits.reshape(-1, 256), y.flatten())
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(sel.parameters(), 1, error_if_nonfinite=True)
                    opt.step()
                    total += loss.detach()
                losses.append(float(total / 36))
                if epoch in (0, 5, 11):
                    print(name, epoch, losses[-1], round(time.monotonic() - tic), flush=True)
            with torch.no_grad():
                readings = {}
                for ids in np.split(np.arange(216, 312), 16):
                    h, y, l = H[ids].float(), Y[ids], L[ids]
                    raw = base(h)

                    def get(scores):
                        return scores.log_softmax(-1).gather(-1, y[..., None]).squeeze(-1).cpu().numpy()

                    for tag, denied in [("intact", False), ("denied", True)]:
                        s = raw + sel(h, y, l, arm, deny=denied)
                        readings.setdefault(tag, []).append(get(s))
                    readings.setdefault("raw", []).append(get(raw))
                    # Same elapsed step, another world. Each donor memory contains only lives already complete there.
                    # Form an actual read with recipient queries and donor keys and values.
                    if arm == "none":
                        readings.setdefault("wrong", []).append(readings["intact"][-1])
                    else:
                        x = sel.n(h)
                        q = sel.query(x).softmax(-1)
                        k = sel.key(x).softmax(-1)
                        v = memory(q, k.roll(1, 0), y.roll(1, 0), l.roll(1, 0), arm)
                        wrong = sel.read(torch.cat([x, 16 * ((v + 1.0e-9).sqrt() - math.sqrt(1.0e-9))], 2))
                        readings.setdefault("wrong", []).append(get(raw + wrong))
                data = {k: np.concatenate(a) for k, a in readings.items()}
                np.testing.assert_allclose(
                    data["intact"][L[216:].cpu().numpy() == 0],
                    data["denied"][L[216:].cpu().numpy() == 0],
                    atol=1.0e-5,
                    rtol=0.0,
                )
                print(
                    "reference bp",
                    np.mean(abs(data["raw"] - ref[216:])),
                    np.corrcoef(data["raw"].ravel(), ref[216:].ravel())[0, 1],
                    flush=True,
                )
                np.savez_compressed(p / (name + ".npz"), **data, curve=losses)
                torch.save(sel.state_dict(), p / (name + ".pt"))
    (R / "memory_parity.json").write_text(
        json.dumps(
            dict(derivative_errors=checks, peak_gib=torch.cuda.max_memory_allocated() / 2**30), indent=1
        )
        + "\n"
    )


if __name__ == "__main__":
    train()
