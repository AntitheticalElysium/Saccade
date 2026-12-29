"""Frozen equations used with the calibration pilots in this experiment.

Source: sibling 20261228_motion_teaches_sight/place.py, before its evaluation
and trust initialization changed. Source digest 37c151ba9e14e5a4abf18b96277e5b0eaf3f2c3b3e1c35a57290bfe451e461b9.
Only the definitions used in this study are retained. This is an experiment
fixture, never an import of the deployed learner.
"""

import math
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

ROOT = Path(__file__).resolve().parents[2]
DEV, STEPS, OLD = "cpu", 64, 64
VIEWS, SIZE, ROUNDS, ASKED = 2, 16, 3, 2
GROUND, NU = 20.0, 5.0


def turn(p, a):
    c, s = (torch.cos(a), torch.sin(a))
    return torch.stack([c * p[..., 0] - s * p[..., 1], s * p[..., 0] + c * p[..., 1]], -1)


def lay(rel, x):
    """What is measured from the camera [.., n, 3], laid out from these places [.., 3]."""
    return torch.cat([turn(rel[..., :2], x[..., None, 2]) + x[..., None, :2], rel[..., 2:]], -1)


def count(x0, u):
    """The path [.., T + 1, 3] counted from x0 [.., 3] by the steps u [.., T, 3], each in the body's axes."""
    a = torch.cat([x0[..., 2:], u[..., 2]], -1).cumsum(-1)
    return torch.cat(
        [torch.cat([x0[..., None, :2], turn(u[..., :2], a[..., :-1])], -2).cumsum(-2), a[..., None]], -1
    )


def steps(x):
    """The steps [.., T, 3] of a path [.., T + 1, 3]."""
    return torch.cat(
        [turn(x[..., 1:, :2] - x[..., :-1, :2], -x[..., :-1, 2]), x[..., 1:, 2:] - x[..., :-1, 2:]], -1
    )


def worse(u, slip, noise, deg):
    """The steps u [B, T, 3] as a robot senses them (drift.sensed): each part [B]."""
    B, T = u.shape[:2]
    d = u[..., :2].norm(dim=-1, keepdim=True)
    part = (d[..., 0].cumsum(1) / GROUND).long().clamp(max=63)
    e = [z.view(B, 1, 1) for z in (slip, noise, deg)]
    xy = u[..., :2] * (1 + e[0] * torch.randn(B, 64, device=u.device).gather(1, part)[..., None]) + e[
        1
    ] * d * torch.randn(B, T, 2, device=u.device)
    return torch.cat(
        [xy, u[..., 2:] + e[2] * math.pi / 180 * (d / 100).sqrt() * torch.randn(B, T, 1, device=u.device)], -1
    )


class Eye(nn.Module):
    """The maze agent's coarse eye (saccade/model.py, Perception.periphery), as its pilot left it, or as an AP1 begins (blank)."""

    def __init__(self, kind):
        super().__init__()
        torch.manual_seed(1)
        self.light, self.p_layers, self.p_out = (
            nn.Sequential(nn.Linear(6, 64), nn.GELU(), nn.Linear(64, 8)),
            nn.ModuleList([nn.Linear(36, 256), nn.Linear(256, 256)]),
            nn.Linear(256, 16),
        )
        self.film = nn.ModuleList([nn.Linear(8, 512) for _ in range(2)])
        for f in self.film:
            (nn.init.zeros_(f.weight), nn.init.zeros_(f.bias))
        if kind == "pilot":
            ck = torch.load(
                ROOT / "artifacts/saccade_asking_maze/p1_world1/ckpt_04.pt",
                weights_only=False,
                map_location="cpu",
                mmap=True,
            )["model"]
            self.load_state_dict(
                {
                    k[len("perception.") :]: z
                    for k, z in ck.items()
                    if k.startswith("perception.") and (not k.startswith("perception.fovea"))
                }
            )

    @torch.no_grad()
    def forward(self, coarse, stats):
        def out(x):
            return 3 * torch.tanh(F.layer_norm(x, x.shape[-1:]) / 3)

        v, h = (out(self.light(stats)), coarse.float() / 127.5 - 1)
        for layer, film in zip(self.p_layers, self.film):
            gain, shift = film(v).unsqueeze(-2).chunk(2, -1)
            h = F.gelu(layer(h)) * (1 + gain) + shift
        return out(self.p_out(h))


class Where(nn.Module):
    def __init__(self, codes=16, width=64):
        super().__init__()
        self.view = nn.Linear(codes, VIEWS * SIZE)
        with torch.no_grad():
            (
                self.view.weight.copy_(
                    torch.cat([nn.init.orthogonal_(torch.empty(SIZE, codes)) for _ in range(VIEWS)])
                ),
                self.view.bias.zero_(),
            )
        R, H, full = (ROUNDS, ASKED, lambda *v: nn.Parameter(torch.tensor(v).expand(ROUNDS, ASKED).clone()))
        self.lean, self.sharp = (nn.Parameter(torch.zeros(R, H, VIEWS)), full(math.log(8.0), math.log(8.0)))
        self.fresh, self.sure, self.none = (nn.Parameter(torch.zeros(R, H)) for _ in range(3))
        self.reach = nn.Parameter(
            torch.tensor([[0.2, 0.05, 1.0], [0.6, 0.1, 2.0]]).log().expand(R, H, 3).clone()
        )
        self.cell = nn.Sequential(nn.Linear(9, 32), nn.GELU(), nn.Linear(32, 1))
        self.moved = nn.Parameter(torch.tensor([0.01, 0.05, 0.2, 0.003, 0.01, 0.02]).log())
        self.hear, self.state = (
            nn.Linear(ROUNDS + ASKED * 11 + 5, width),
            nn.GRU(width, width, batch_first=True),
        )
        self.say = nn.Linear(width, ROUNDS * (ASKED + 2))
        (nn.init.zeros_(self.say.weight), nn.init.zeros_(self.say.bias), nn.init.zeros_(self.cell[2].weight))
        nn.init.constant_(self.cell[2].bias, -2.0)

    def code(self, look):
        return F.normalize(self.view(look.float()).unflatten(-1, (VIEWS, SIZE)), dim=-1, eps=0.001).flatten(
            -2
        )

    def noise(self, u):
        """What the steps u [.., 3] add to the doubt: variances along and across [..], and of the heading [..]."""
        d2, s = (u[..., :2].square().sum(-1), (2 * self.moved).exp())
        return (
            s[0] + s[1] * d2 + s[2] * (d2 + 1e-09).sqrt() * 0.05,
            s[3] ** 1 + s[4] * (d2 + 1e-09).sqrt() * 0.05 + s[5] * u[..., 2].square(),
        )

    def ask(self, r, p, q, h, m, k, a, ok, bulk):
        """In each of G streams, Q surfaces at p [G, Q, 3] with codes q ask E memories at m [G, E, 3], codes k, facts a [G, E, 2]; h [G, Q, H]: 1 / (2 reach^2). -> [G, Q, H, 10]: found; the answer's place, its second moments, age, doubt; likeness."""
        like = torch.stack([x @ y.mT for x, y in zip(q.split(SIZE, -1), k.split(SIZE, -1))])
        far = (p.square().sum(-1)[..., None] + m.square().sum(-1)[:, None] - 2 * p @ m.mT).clamp(min=0)
        base, out = (m[..., :2], [])
        table = torch.cat([m, base.square(), base[..., :1] * base[..., 1:], a], -1)
        share = self.lean[r].softmax(-1)
        for i in range(ASKED):
            alike = torch.einsum("v,vgqe->gqe", share[i], like)
            z = (
                self.sharp[r, i].exp() * alike
                - h[..., i, None] * far
                + (bulk[:, None] - self.fresh[r, i] * a[..., 0] - self.sure[r, i] * a[..., 1])[:, None]
            )
            z = z.masked_fill(~ok[:, None], -torch.inf)
            top = torch.logsumexp(z, -1)
            w = (z - top[..., None]).exp().nan_to_num(0.0)
            out.append(
                torch.cat(
                    [
                        torch.sigmoid(top - self.none[r, i])[..., None],
                        w @ table,
                        (w * alike).sum(-1, keepdim=True),
                    ],
                    -1,
                )
            )
        return torch.stack(out, 2)

    def compare(self, r, x, P, seen, mem):
        """Round r, from the places x [B, T, 3] believed in, with their doubt P [B, T, 3, 3]: slope b [B, T, H, 3] and curvature C [B, T, H, 3, 3] of the fit, and what the answers say of themselves [B, T, H, 11]."""
        rel, q, on = seen
        p, depth = (lay(rel, x), rel.norm(dim=-1))
        e, doubt = ((2 * self.reach[r]).exp(), (P[..., 0, 0] + P[..., 1, 1]) / 2)
        r2 = e[:, 0] + e[:, 1] * depth[..., None].square() + e[:, 2] * doubt[..., None, None]
        got = []
        for g in torch.arange(len(x)).split(4):
            args = (
                r,
                p[g].flatten(1, 2),
                q[g].flatten(1, 2),
                0.5 / r2[g].flatten(1, 2),
                *(z[g] for z in mem),
            )
            got.append(
                checkpoint(self.ask, *args, use_reentrant=False)
                if torch.is_grad_enabled()
                else self.ask(*args)
            )
        y = torch.cat(got).unflatten(1, p.shape[1:3])
        found, at, (sxx, syy, sxy), age, was, like = (
            y[..., 0],
            y[..., 1:4],
            y[..., 4:7].unbind(-1),
            y[..., 7],
            y[..., 8],
            y[..., 9],
        )
        off = at - p[..., None, :]
        cxx, cyy, cxy = (sxx - at[..., 0].square(), syy - at[..., 1].square(), sxy - at[..., 0] * at[..., 1])
        mid, half = ((cxx + cyy) / 2, (cxx - cyy) / 2)
        gap = (half.square() + cxy.square() + 1e-06 * r2.square()).sqrt()
        g1, g2 = ((1 - (mid + gap) / r2).clamp(min=0), (1 - (mid - gap) / r2).clamp(min=0))
        say = torch.stack(
            [
                found,
                like,
                r2.log(),
                depth.log()[..., None].expand_as(found),
                age / 5,
                was,
                (mid / r2).clamp(max=3),
                off[..., :2].norm(dim=-1) / r2.sqrt(),
                off[..., 2].abs() / r2.sqrt(),
            ],
            -1,
        )
        w = found * F.softplus(self.cell(say)[..., 0]) * on[..., None] / r2
        a, d = ((g1 + g2) / 2, (g1 - g2) / (2 * gap))
        hxx, hyy, hxy = (w * (a + d * half), w * (a - d * half), w * d * cxy)
        arm = turn(rel[..., :2], x[..., None, 2])
        jx, jy = (-arm[..., 1, None], arm[..., 0, None])
        b = torch.stack(
            [
                (w * off[..., 0]).sum(2),
                (w * off[..., 1]).sum(2),
                (w * (off[..., 0] * jx + off[..., 1] * jy)).sum(2),
            ],
            -1,
        )
        xt, yt = (hxx * jx + hxy * jy, hxy * jx + hyy * jy)
        C = torch.stack(
            [
                torch.stack([hxx.sum(2), hxy.sum(2), xt.sum(2)], -1),
                torch.stack([hxy.sum(2), hyy.sum(2), yt.sum(2)], -1),
                torch.stack([xt.sum(2), yt.sum(2), (xt * jx + yt * jy).sum(2)], -1),
            ],
            -2,
        )
        n, f = (on.sum(2, keepdim=True).clamp(min=1), found * on[..., None])

        def mean(z):
            return (f * z).sum(2) / f.sum(2).clamp(min=0.001)

        jump = (invert(C + invert(P)[:, :, None]) @ b[..., None])[..., 0]
        body = torch.cat([turn(jump[..., :2], -x[..., None, 2]), jump[..., 2:]], -1)
        size = torch.stack([P[..., 0, 0], P[..., 1, 1], P[..., 2, 2]], -1).sqrt()[:, :, None]
        tell = torch.cat(
            [
                torch.stack(
                    [f.sum(2) / n, mean(like), mean(age) / 5, mean(was), mean(off[..., :2].norm(dim=-1))], -1
                ),
                body.abs().clamp(max=4),
                (body / size).abs().clamp(max=20).log1p(),
            ],
            -1,
        )
        return (b, C, tell)

    def follow(self, x0, P0, u, proof=None, more=None):
        """The path from x0 [B, 3] with its doubt P0 by the steps u [B, T, 3], weighed at each step against what sight proves: (b, C) [B, T, 3 ..] found from the places `at`. more [B, T, 2]: added doubt. -> places and doubts, after and before sight.
        The Kalman filter around the path `at`, all steps at once: an associative scan (Sarkka and Garcia-Fernandez 2021, arXiv 1905.13002). walked() is its reference, step by step."""
        (along, spin), T = (self.noise(u), u.shape[1])
        add = torch.stack([along, along, spin], -1) + (0 if more is None else more[..., [0, 0, 1]])
        Q = torch.diag_embed(add)
        b, L, at = (
            proof if proof is not None else (torch.zeros_like(u), torch.zeros_like(Q), count(x0, u)[:, 1:])
        )
        was = torch.cat([x0[:, None], at[:, :-1]], 1)
        v = turn(u[..., :2], was[..., 2])
        A_ = torch.eye(3, device=u.device, dtype=u.dtype).expand_as(Q).clone()
        A_[..., 0, 2], A_[..., 1, 2] = (-v[..., 1], v[..., 0])
        c = torch.cat([was[..., :2] + v, was[..., 2:] + u[..., 2:]], -1) - at
        identity, up = (torch.eye(3, device=u.device, dtype=u.dtype), lambda z: z[..., None])
        K = undo(identity + Q @ L)
        A, m, S, n, J = (
            K @ A_,
            K @ (up(c) + Q @ up(b)),
            K @ Q,
            A_.mT @ K.mT @ (up(b) - L @ up(c)),
            A_.mT @ K.mT @ L @ A_,
        )
        P1 = A_[:, :1] @ P0[:, None] @ A_[:, :1].mT + Q[:, :1]
        K1 = undo(identity + P1 @ L[:, :1])
        A, m, S = (
            torch.cat([first, z[:, 1:]], 1)
            for first, z in ((A[:, :1] * 0, A), (K1 @ (up(c[:, :1]) + P1 @ up(b[:, :1])), m), (K1 @ P1, S))
        )
        n, J = (torch.cat([z[:, :1] * 0, z[:, 1:]], 1) for z in (n, J))
        far = 1
        while far < T:
            (Ai, mi, Si, ni, Ji), (Aj, mj, Sj, nj, Jj) = (
                [z[:, :-far] for z in (A, m, S, n, J)],
                [z[:, far:] for z in (A, m, S, n, J)],
            )
            K = undo(identity + Si @ Jj)
            AK = Aj @ K
            new = (
                AK @ Ai,
                AK @ (mi + Si @ nj) + mj,
                AK @ Si @ Aj.mT + Sj,
                Ai.mT @ K.mT @ (nj - Jj @ mi) + ni,
                Ai.mT @ K.mT @ Jj @ Ai + Ji,
            )
            A, m, S, n, J = (torch.cat([z[:, :far], y], 1) for z, y in zip((A, m, S, n, J), new))
            far *= 2
        S = (S + S.mT) / 2
        e, E = (torch.cat([m[:, :1] * 0, m[:, :-1]], 1), torch.cat([P0[:, None], S[:, :-1]], 1))
        return (at + m[..., 0], S, at + (A_ @ e)[..., 0] + c, A_ @ E @ A_.mT + Q)

    def walked(self, x0, P0, u, proof, more=None):
        """follow(), one step after the other."""
        (along, spin), (b, L, at), out, e, P = (self.noise(u), proof, [], torch.zeros_like(x0), P0)
        for t in range(u.shape[1]):
            was = at[:, t - 1] if t else x0
            v = turn(u[:, t, :2], was[:, 2])
            J = torch.eye(3, device=u.device, dtype=u.dtype).repeat(len(x0), 1, 1)
            J[:, 0, 2], J[:, 1, 2] = (-v[:, 1], v[:, 0])
            e = (
                (J @ e[..., None])[..., 0]
                + torch.cat([was[:, :2] + v, was[:, 2:] + u[:, t, 2:]], -1)
                - at[:, t]
            )
            P = J @ P @ J.mT + torch.diag_embed(
                torch.stack([along[:, t], along[:, t], spin[:, t]], -1)
                + (0 if more is None else more[:, t][:, [0, 0, 1]])
            )
            before = (at[:, t] + e, P)
            P = invert(invert(P) + L[:, t])
            e = e + (P @ (b[:, t] - (L[:, t] @ e[..., None])[..., 0])[..., None])[..., 0]
            out.append((at[:, t] + e, P, *before))
        return [torch.stack(z, 1) for z in zip(*out)]

    def forward(self, x0, P0, u, seen, mem, state=None):
        """-> per round (places, doubts, places before sight, doubts before sight, trust); and the judge's state."""
        x, P, bx, bP = self.follow(x0, P0, u)
        outs, now = ([], [])
        for r in range(ROUNDS):
            b, C, tell = self.compare(r, x.detach(), P.detach(), seen, mem)
            size = torch.stack([(P[..., 0, 0] + P[..., 1, 1]) / 2, P[..., 2, 2]], -1).detach().log() / 4
            s = self.hear(
                torch.cat(
                    [
                        F.one_hot(torch.full(u.shape[:2], r, device=u.device), ROUNDS).float(),
                        tell.flatten(2),
                        u,
                        size,
                    ],
                    -1,
                )
            )
            y, h = self.state(F.gelu(s), None if state is None else state[r])
            now.append(h.detach())
            y = self.say(y).unflatten(-1, (ROUNDS, ASKED + 2))[..., r, :]
            trust, more = (
                torch.sigmoid(y[..., :ASKED] + 1),
                F.softplus(y[..., ASKED:] - 5).square() * torch.tensor([1.0, 0.05], device=u.device),
            )
            proof = ((trust[..., None] * b).sum(2), (trust[..., None, None] * C).sum(2), x.detach())
            x, P, bx, bP = self.follow(x0, P0, u, proof, more)
            outs.append((x, P, bx, bP, trust))
        return (outs, now)


def undo(A):
    """The inverse of any 3 x 3 matrices, written out."""
    x, y, z = A.unbind(-1)
    rows = torch.stack([torch.linalg.cross(y, z), torch.linalg.cross(z, x), torch.linalg.cross(x, y)], -2)
    return rows / (x * rows[..., 0, :]).sum(-1)[..., None, None]


def invert(A):
    """The inverse of symmetric 3 x 3 matrices, written out."""
    a, b, c, d, e, f = (A[..., 0, 0], A[..., 0, 1], A[..., 0, 2], A[..., 1, 1], A[..., 1, 2], A[..., 2, 2])
    x, y, z = (d * f - e * e, c * e - b * f, b * e - c * d)
    det = (a * x + b * y + c * z).clamp(min=1e-20)
    u, v, w = (a * f - c * c, b * c - a * e, a * d - b * b)
    return (
        torch.stack([torch.stack([x, y, z], -1), torch.stack([y, u, v], -1), torch.stack([z, v, w], -1)], -2)
        / det[..., None, None]
    )


def miss(x, P, true):
    """How badly a place and its doubt foresee where it was (Student's tails), in nats."""
    e, A = (true - x, invert(P))
    m = (e[..., None, :] @ A @ e[..., None])[..., 0, 0]
    return (
        0.5 * (NU + 3) * torch.log1p(m / NU)
        + 0.5 * torch.linalg.det(P.double()).clamp(min=1e-30).log().float()
    )


@torch.no_grad()
def practise(data, net, B, rows, cells, teacher):
    """B stretches of STEPS frames, each in another maze: from some moment t0 before them the movement is made worse. -> what follow and compare need, and the true answers."""
    M, dev = (len(data["pose"]), DEV)
    i, s = (torch.randint(M, (B,), device=dev), torch.randint(OLD, 1001 - STEPS, (B,), device=dev))

    def log(lo, hi):
        return torch.exp(torch.rand(B, device=dev) * math.log(hi / lo) + math.log(lo))

    x = data["pose"][i]
    if teacher == "drifting":
        x = count(
            x[:, 0],
            worse(steps(x), *(torch.full((B,), v, device=dev, dtype=x.dtype) for v in (0.05, 0.05, 5.0))),
        )
    u, lane, t = (steps(x), torch.arange(B, device=dev), torch.arange(1000, device=dev))
    ago = torch.exp(torch.rand(B, device=dev) * s.log()).long()
    t0, fine = (s - ago, torch.rand(B, device=dev) < 0.2)
    bad = worse(u, log(0.005, 0.1) * ~fine, log(0.005, 0.1) * ~fine, log(0.5, 10.0) * ~fine)
    slip, when = (torch.rand(B, device=dev) < 0.2, t0 + (torch.rand(B, device=dev) * (s + STEPS - t0)).long())
    way, far = (torch.rand(B, device=dev) * 2 * math.pi, log(0.1, 2.0) * slip)
    bad[lane, when.clamp(max=999)] += torch.stack(
        [far * way.cos(), far * way.sin(), far * 0.15 * torch.randn(B, device=dev)], -1
    )
    since = t[None] >= t0[:, None]
    believed = count(x[:, 0], torch.where(since[..., None], bad, u))
    along, spin = net.noise(u.float())
    va, vs = ((z * since).cumsum(1) for z in (along, spin))
    gone = (believed[:, 1:, :2] - believed[lane, t0, None, :2]).float().square().sum(-1)
    pos = F.pad(va + vs * gone / 3, (1, 0)) + 0.0004
    ang = F.pad(vs, (1, 0)) + 1e-05
    row, cell = (
        (torch.rand(B, rows, device=dev) * s[:, None]).long(),
        torch.randint(81, (B, rows), device=dev),
    )
    ii = i[:, None]
    m = lay(data["rel"][ii, row, cell][:, :, None].double(), believed[lane[:, None], row])[:, :, 0]
    mid = believed[lane, s - 1, :2]
    m = torch.cat([m[..., :2] - mid[:, None], m[..., 2:]], -1).float()
    a = torch.stack([(s[:, None] - row).float().log(), 0.5 * pos[lane[:, None], row].log()], -1)
    at = s[:, None] + torch.arange(STEPS, device=dev)
    solid = data["solid"][ii, at]
    some = (torch.rand(solid.shape, device=dev) + solid).topk(cells, -1).indices

    def pick(z):
        return z[ii, at].gather(2, some[..., None].expand(-1, -1, -1, z.shape[-1]))

    start = torch.cat([mid * 0, believed[lane, s - 1, 2:]], -1).float()
    true = torch.cat(
        [x[lane[:, None], at][..., :2] - mid[:, None], x[lane[:, None], at][..., 2:]], -1
    ).float()
    P0 = torch.diag_embed(torch.stack([pos[lane, s - 1], pos[lane, s - 1], ang[lane, s - 1]], -1))
    felt = torch.where(since[..., None], bad, u)[lane[:, None], at - 1].float()
    bulk = (s * 81 / rows).log()
    return dict(
        x0=start,
        P0=P0,
        u=felt,
        rel=pick(data["rel"]),
        look=pick(data["look"]),
        on=solid.gather(2, some),
        m=m,
        mlook=data["look"][ii, row, cell],
        a=a,
        ok=data["solid"][ii, row, cell],
        bulk=bulk,
        true=true,
    )
