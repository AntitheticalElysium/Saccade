"""Read a displacement from the frozen sixth block, with all classes available at all commands."""

from .lib import init, OUT, dump, F, D, T, M
from .probe import Tap
from torch import nn
import numpy as np
import torch
import time
import sys
import torch.nn.functional as fn
from unittest.mock import patch


class Six(nn.Module):
    def __init__(self, n, atoms):
        super().__init__()
        self.n = n
        self.register_buffer("atoms", atoms.float())
        self.register_buffer("mu", torch.zeros(1552))
        self.register_buffer("sd", torch.ones(1552))
        self.net = nn.Sequential(
            nn.Linear(1552, 96), nn.GELU(), nn.Linear(96, 64), nn.GELU(), nn.Linear(64, n * len(atoms))
        )

    def forward(self, x, a):
        H = self.net(((x.float() - self.mu) / self.sd).clamp(-8, 8))
        return H.view(len(x), self.n, -1)[torch.arange(len(x), device=x.device), a]

    def point(self, x, a):
        with torch.autocast("cuda", enabled=False):
            logits = self(x.float(), a)
            return self.atoms[logits.argmax(1)].long(), logits.softmax(-1)


@torch.no_grad()
def get(w, tap, episodes, starts, seed):
    a = F.contexts(w, episodes, starts, 40, seed)
    dev = w.device
    r, t = torch.where(a["a"][:, 8:] >= 0)
    t = t + 8
    ix = t[:, None] + torch.arange(-w.den.window, 0, device=dev)
    k = a["k0"][r[:, None], ix]
    angles = (48 - (8 + t))[:, None, None, None, None] * w.den.f_time
    kv = [(M.rope(k, angles), a["v0"][r[:, None], ix]), (None, None)]
    cmd = a["a"][r, t, None]
    gen = torch.Generator(device=dev).manual_seed(seed + 17)

    def rnd(j):
        return torch.randn(len(r), 1, *w.shape[j], generator=gen, device=dev)

    p, v = rnd(0), rnd(2)
    code = torch.full_like(cmd, M.shortcut_code(0, 2, w.den.k_max))
    fix = a["fix"][r, t, None]
    with T.autocast(dev, w.cfg), patch.object(w.den.record_read, "forward", lambda x: x):
        den = w.den
        tok, ang = den.embed(
            (p, p.new_zeros(len(r), 1, *w.shape[1]), v), (a["m"][r, t, None], a["rec"][r, t, None]), fix
        )
        c = den.conds(code, cmd)
        for b in den.blocks[:6]:
            if b.temporal:
                tok = b(
                    tok, c, torch.full((len(r), 1, 1), 48.0, device=dev) * den.f_time, None, kv[0], den.phys
                )[0]
            else:
                tok = b(tok, c, ang, None, None, den.phys)[0]
    return tap.encode(tok).cpu(), cmd[:, 0].cpu(), (a["pos"][r, t] - a["pos"][r, t - 1]).cpu()


def fit(seed):
    dest = OUT / f"head_{seed}.pt"
    if dest.exists():
        return
    w = init(seed)
    tap = Tap(w)
    eps = [e for e in D.load_split(w.cfg)["train"] if e.T >= 40]
    rng = np.random.default_rng(151245)
    eps = [eps[i] for i in rng.choice(len(eps), 544, False)]
    starts = [int(rng.integers(e.T - 38)) for e in eps]
    data = []
    tic = time.monotonic()
    for i in range(0, len(eps), 8):
        data.append(get(w, tap, eps[i : i + 8], starts[i : i + 8], 152000 + i))
        if i % 128 == 0:
            print("head", seed, i, round(time.monotonic() - tic), flush=True)
    x, a, y = [torch.cat(t).cuda() for t in zip(*data)]
    boundary = 480 * 32
    torch.manual_seed(812419)
    learner = Six(w.den.action.num_embeddings, w.motion.protos).cuda()
    learner.mu.copy_(x[:boundary].mean(0))
    learner.sd.copy_(x[:boundary].std(0).clamp_min(0.005))
    correct = (y[:, None] == learner.atoms).all(-1)
    assert correct.any(1).all()
    t = correct.long().argmax(1)
    opt = torch.optim.AdamW(learner.parameters(), lr=0.0015)
    trials = []
    best = 1.0e9
    for i in range(800):
        ix = torch.randint(boundary, (256,), device=w.device)
        opt.zero_grad(set_to_none=True)
        loss = fn.cross_entropy(learner(x[ix], a[ix]), t[ix])
        loss.backward()
        opt.step()
        if (i + 1) % 100 == 0:
            with torch.no_grad():
                pred = learner(x[boundary:], a[boundary:])
                ref = t[boundary:]
                c = a[boundary:]
                active = (c >= 1) & (c <= 4)
                nll = fn.cross_entropy(pred, ref).item()
                trials.append(
                    [
                        i + 1,
                        nll,
                        float((pred.argmax(1) == ref).float().mean()),
                        float((pred.argmax(1)[active] == ref[active]).float().mean()),
                    ]
                )
                if nll < best:
                    best = nll
                    T.atomic_checkpoint(learner.state_dict(), OUT / f"head_{seed}_best.pt")
    (OUT / f"head_{seed}_best.pt").replace(dest)
    dump(
        dest.with_suffix(".json"),
        dict(n_train=boundary, n_validation=len(a) - boundary, seconds=time.monotonic() - tic, trials=trials),
    )
    print("trained", seed, min(trials, key=lambda x: x[1]))


def load(w):
    net = Six(w.den.action.num_embeddings, w.motion.protos).cuda()
    net.load_state_dict(torch.load(OUT / f"head_{w.seed}.pt", map_location="cuda", weights_only=True))
    return net.eval()


if __name__ == "__main__":
    fit(int(sys.argv[1]))
