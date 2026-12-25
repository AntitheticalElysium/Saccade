"""Reorder retrieval and evaluation. Same frozen geometry, movement and cue projections."""

from .core import torch, np, log, time, exists, load, save, write, SEEDS, RUN, se, guard, sys
from . import relate, episodes, match
from torch import nn
from torch.nn import functional as F
from copy import deepcopy


def selector(s):
    m = match.Match()
    m.load_state_dict(
        torch.load(RUN / f"tuned_exposed_{s}.pt", map_location="cpu", weights_only=True)["state"]
    )
    return m.eval()


def basis(s):
    w = selector(s).head[0].weight[:, :243].detach().reshape(-1, 81).double()
    old, sv, vh = torch.linalg.svd(w, full_matrices=False)
    return vh[:8].float().contiguous(), float(sv[:8].square().sum() / sv.square().sum())


def label(role, s):
    return f"address_{role}_{s}"


@torch.no_grad()
def prep(role, short):
    tic = time.monotonic()
    tag = "q" if role == "dev" else "p"
    d, z = episodes.split("p", tag, role)
    ev = load("event_" + role)
    x = load(f"offers_p_{role}_{tag}")
    idx = z["index"]
    y = np.searchsorted(ev["ep"], x["e"])
    np.testing.assert_array_equal(ev["ep"][y], x["e"])
    np.testing.assert_array_equal(d["t"][idx].numpy(), x["t"])
    p = torch.from_numpy(
        load("ordinary_inputs")["states"] if role == "dev" else load("utility_p_" + role)["p"]
    )
    for s, seed in zip(SEEDS, episodes.SEEDS):
        name = label(role, s)
        if exists(name):
            continue
        guard()
        code = relate.binding(s, False)
        spatial, energy = basis(s)
        fore = episodes.sweep.rebuild("store:forecast_detach", seed, "p", "cpu")
        prev = []
        for j in torch.arange(len(p)).split(8):
            values = F.normalize(code.q(p[j].float()), dim=-1)
            prev.append((spatial @ values).half())
        q = []
        raw = []
        for i in torch.arange(len(idx)).split(96):
            g = idx[i]
            v = fore(d, g, z["plans"][i], detail=True)
            alpha = v[-1]
            sp = F.normalize(code.k(d["store"][g].float()), dim=-1) * (d["old_time"][g] >= 0)[..., None]
            q.append((alpha.flatten(1, 3) @ sp).half())
            raw.append(v[1])
        latent = torch.cat(q)
        u = torch.cat(prev)
        pred = torch.cat(raw).numpy()
        prior = load(f"utility_exposed_{role}_{s}")
        np.testing.assert_allclose(prior["raw"], pred, atol=0.0001, rtol=0.0001)
        wr = selector(s)
        sample = np.arange(min(len(idx), 256))
        k = torch.tensor(ev["a"][y[sample]].astype(int))
        r = torch.tensor(ev["r"][y[sample]]).float()
        allowed = torch.arange(k.size(1))[None] < torch.tensor(x["t"][sample])[:, None]
        strength = wr.event(torch.cat([wr.cmd(k), r[..., None]], 2)).exp().squeeze(-1) * allowed
        strength /= strength.sum(1, keepdims=True) + wr.null.exp()
        pooled = (strength[:, None] @ u[y[sample]].flatten(2).float()).view(len(k), 8, 64)
        score = latent[sample].float() @ pooled.transpose(1, 2)
        ref = (
            torch.from_numpy(prior["correct"][sample])
            .reshape_as(score.new_empty(len(k), score.shape[1], 81))
            .float()
            @ spatial.T
        )
        rms = float((score - ref).square().mean().sqrt())
        assert rms < 0.003
        log(role, s, round(time.monotonic() - tic, 1), "energy", energy, "replay", rms)
        save(
            name,
            q=latent.numpy(),
            u=u.numpy(),
            ix=y,
            raw=pred,
            energy=np.float64(energy),
            rms=np.float64(rms),
        )
        if short:
            return


def batch(role, s, dev):
    f = load(label(role, s))
    tag = "q" if role == "dev" else "p"
    opt = load(f"offers_p_{role}_{tag}")
    ev = load("event_" + role)
    return {
        k: torch.as_tensor(v, device=dev)
        for k, v in dict(**f, **opt, old_c=ev["a"].astype(int), old_r=ev["r"].astype("f")).items()
    }


class Access(nn.Module):
    def __init__(self, s, conditional):
        super().__init__()
        m = selector(s)
        self.s = s
        self.conditional = conditional
        self.cmd = m.cmd.requires_grad_(False)
        self.event = m.event
        self.null = m.null
        self.sim = nn.Linear(24, 1, bias=False)
        nn.init.zeros_(self.sim.weight)
        self.head = nn.Sequential(
            nn.Linear(24 + 9, 64), nn.SiLU(), nn.Linear(64, 24), nn.SiLU(), nn.Linear(24, 1)
        )
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, d, i, ctl="full", inspect=False):
        raw = d["raw"][i]
        b, n, h = raw.shape
        rows = d["ix"][i]
        t = d["t"][i]
        allowed = torch.arange(d["u"].size(1), device=t.device)[None] < t[:, None]
        if ctl == "remove":
            allowed = allowed & False
        if ctl == "eight":
            allowed = allowed & ((t[:, None] - torch.arange(allowed.size(1), device=t.device)[None]) <= 8)
        query = d["q"][i]
        keys = d["u"][rows]
        old = self.cmd(d["old_c"][rows])
        r = d["old_r"][rows]
        # shape b x candidate-step x 3 x event x 8
        v = torch.bmm(query, keys.flatten(1, 2).transpose(1, 2)).reshape(b, n * h, 3, keys.size(1), 8)
        v = v.transpose(2, 3).flatten(3)
        pred = self.event(torch.cat([old, r[..., None]], 2)).transpose(1, 2)
        # Score each individual encounter. The common control only sees the average content request.
        link = v.mean(1, keepdims=True) if not self.conditional or ctl == "common" else v
        term = F.linear(link, self.sim.weight.to(link.dtype)).squeeze(-1).float()
        if ctl == "rotate":
            term = term.reshape(b, n, h, -1).roll(1, 1).flatten(1, 2)
        score = pred + term
        x = torch.cat(
            [score.masked_fill(~allowed[:, None], -torch.inf), self.null.expand(b, score.size(1), 1)], 2
        ).softmax(2)[:, :, :-1]
        ans = (x.to(v.dtype)[..., None] * v).sum(2).float()
        value = (
            self.head(
                torch.cat([ans.reshape(b, n, h, 24), raw[..., None], self.cmd(d["a"][i].long())], -1)
            ).squeeze(-1)
            + raw
        )
        total = (value * 0.997 ** torch.arange(h, device=value.device)).sum(2)
        if inspect:
            tv = (x - x.mean(1, keepdims=True)).abs().sum(2).mean(1) * 0.5
            return total, value, tv
        return total, value


@torch.no_grad()
def predictions(m, d, ctl="full"):
    out = [m(d, i, ctl, True) for i in torch.arange(len(d["t"]), device=d["t"].device).split(24)]
    return tuple(torch.cat(rows) for rows in zip(*out))


def fit(s, cond, tr, va, smoke):
    p = RUN / f"per_step_{s}_{int(cond)}.pt"
    torch.manual_seed(s + 401)
    m = Access(s, cond).cuda()
    if p.exists() and not smoke:
        m.load_state_dict(torch.load(p, map_location="cpu", weights_only=True)["state"])
        return m.eval()
    opt = torch.optim.AdamW(
        [
            dict(params=m.sim.parameters(), lr=0.009),
            dict(params=list(m.event.parameters()) + [m.null] + list(m.head.parameters()), lr=0.001),
        ],
        weight_decay=0.005,
    )
    best = np.inf
    hist = []
    tic = time.monotonic()
    gen = torch.Generator().manual_seed(964 + s)
    for k in range(2 if smoke else 12):
        for g in torch.randperm(256 if smoke else len(tr["t"]), generator=gen).split(48):
            i = g.cuda()
            opt.zero_grad(set_to_none=True)
            score = episodes.objective(tr, i, m(tr, i))
            score.backward()
            nn.utils.clip_grad_norm_(m.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
        ev = float(episodes.objective(va, torch.arange(len(va["t"]), device="cuda"), predictions(m, va)))
        hist.append(ev)
        if ev < best:
            best = ev
            at = k
            state = deepcopy(m.state_dict())
        if k - at >= 3:
            break
    m.load_state_dict(state)
    if not smoke:
        torch.save(dict(state={k: v.cpu() for k, v in state.items()}, hist=hist, at=at), p)
    log(
        s,
        cond,
        at,
        best,
        round(time.monotonic() - tic, 2),
        round(torch.cuda.max_memory_allocated() / 2**30, 2),
    )
    return m.eval()


@torch.no_grad()
def check(m, d):
    i = torch.arange(24, device="cuda")
    b = d["ix"][i]
    keep = torch.arange(d["u"].size(1), device="cuda")[None] < d["t"][i, None]
    z = {**d, "ix": i}
    for k in ["old_c", "old_r", "u"]:
        z[k] = d[k][b].clone()
        z[k][~keep] = 0
    base = m(d, i)[0]
    torch.testing.assert_close(base, m(z, i)[0], atol=0, rtol=0)
    for k in ["q", "a", "raw"]:
        x = d[k][i]
        z[k] = x.view(len(i), 8, -1).flip(1).reshape(x.shape)
    torch.testing.assert_close(base.flip(1), m(z, i)[0], atol=0.0001, rtol=0.0001)


def main(test):
    torch.cuda.set_per_process_memory_fraction(0.4)
    out = {}
    stats = []
    for s in SEEDS[:1] if test else SEEDS:
        tr = batch("train", s, "cuda")
        va = batch("valid", s, "cuda")
        models = [fit(s, k, tr, va, test) for k in (False, True)]
        del tr, va
        dev = batch("dev", s, "cuda")
        for j, model in enumerate(models):
            check(model, dev)
            for ctl in ["full", "rotate", "common", "eight", "remove"] if j else ["full"]:
                v, r, tv = predictions(model, dev, ctl)
                assert torch.isfinite(v).all()
                name = ctl if j else "shared"
                out.setdefault(name, []).append(v.cpu().numpy())
                if name == "full":
                    out.setdefault("tv", []).append(tv.cpu().numpy())
        stats.append([float(dev["energy"]), float(dev["rms"])])
        del models, dev
    if test:
        return
    x = load("utility_exposed_test")
    z = {k: np.stack(v) for k, v in out.items()}
    z["earlier"] = x["correct"]
    z["frozen"] = x["frozen"]
    z["none"] = x["self"]
    save("conditioned", e=x["e"], y=x["y"], **z)
    report = {}
    for k, v in z.items():
        if k == "tv":
            continue

        def pay(w):
            return x["y"][np.arange(len(x["e"])), w.argmax(2)].mean(0)

        def contrast(w):
            return np.var(w - x["y"], axis=2).mean(0)

        report[k] = dict(
            pay=se(x["e"], pay(z["full"]), reference=pay(v)),
            contrast=se(x["e"], contrast(z["full"]), reference=contrast(v)),
        )
        log(k, report[k]["pay"])
    write("conditioned", dict(basis=stats, tv=se(x["e"], z["tv"].mean(0)), comparisons=report))


if __name__ == "__main__":
    if "--prepare" in sys.argv:
        for role in ["dev", "valid", "train"]:
            prep(role, "--test" in sys.argv)
    else:
        main("--test" in sys.argv)
