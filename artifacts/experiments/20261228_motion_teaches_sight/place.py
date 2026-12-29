"""Can the agent's own movement teach its sight where it is? (PLAN.md.) No world model: a small module, the looks as the maze agent's eye codes them, true walks, a sense of movement made worse (../20261227_spatial_belief/drift.py).

    python place.py prepare                               # 480 mazes of the training corpus and the 24 of the earlier tests: coarse cells, depth, poses -> CACHE
    python place.py learn NAME [key=value ..]             # eye=pilot|blank   teacher=exact|drifting|own (with lives=0)   sense=true|guessed   updates=..   seed=..          -> CACHE/NAME.pt
    python place.py walk NAME [key=value ..]              # looks=own|wrong   old=1|0   robot=poor|good|none   slip=metres   at=updates   -> CACHE/walk-NAME-....npz
    python place.py table [NAME ..]

A place is (x, y, heading). A memory of a surface: where it was filed, its look, how many rows ago, and how unsure the agent was of its place then. What it sees asks in rounds:

    score(surface, memory) = sharpness . sum over the views of share . likeness  -  distance^2 / (2 reach^2)  -  recency . log(age)  -  sureness . log(doubt then)

beside "nothing". F(place) = the sum over the surfaces in view of log(e^nothing + sum over memories of e^score) says how well a place fits. One round is one step up F in closed form: its slope is found . (answer - point) / reach^2; its curvature, found . (1 - spread / reach^2) / reach^2 in each direction, where spread is the
covariance of the memories that answered: along a bare wall it equals reach^2, and sight says nothing. The step is weighed against the place counted from the movement, by the doubt (a Kalman step). A recurrent judge (a stand-in for Mamba) says how far to trust each question's answers and how much doubt to add.
It learns by losing itself: from a moment t0 on its movement is made worse, the moments since are filed where it then believed itself to be, and 64 steps are asked where they are. The answer is what its movement said before it was made worse."""
import json, math, os, sys, time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
CACHE = Path.home() / ".cache/saccade_runs/20261228_motion_teaches_sight"
sys.path.append(str(HERE.parent / "20261227_spatial_belief"))
sys.path.append(str(HERE.parent / "20261228_sensed_place"))
sys.path.insert(0, str(HERE.parent / "20261225_grown_together/arm/maze"))   # (the pilot's checkpoint holds its own classes)
DEV, STEPS, OLD, SHARDS = os.environ.get("PLACE_DEV", "cuda"), 64, 64, range(10, 30)
VIEWS, SIZE, ROUNDS, ASKED = 2, 16, 3, 2                                 # as in the shared key: two views of 16 numbers of a look; three rounds; two questions per surface: one near, one wide
GROUND, NU = 20., 5.                                                     # drift.py's; the loss's tails (Student)


def turn(p, a):
    c, s = torch.cos(a), torch.sin(a)
    return torch.stack([c * p[..., 0] - s * p[..., 1], s * p[..., 0] + c * p[..., 1]], -1)


def lay(rel, x):
    """What is measured from the camera [.., n, 3], laid out from these places [.., 3]."""
    return torch.cat([turn(rel[..., :2], x[..., None, 2]) + x[..., None, :2], rel[..., 2:]], -1)


def count(x0, u):
    """The path [.., T + 1, 3] counted from x0 [.., 3] by the steps u [.., T, 3], each in the body's axes."""
    a = torch.cat([x0[..., 2:], u[..., 2]], -1).cumsum(-1)
    return torch.cat([torch.cat([x0[..., None, :2], turn(u[..., :2], a[..., :-1])], -2).cumsum(-2), a[..., None]], -1)


def back(u):
    """The steps u [.., 3], each walked the other way."""
    return torch.cat([-turn(u[..., :2], -u[..., 2]), -u[..., 2:]], -1)


def steps(x):
    """The steps [.., T, 3] of a path [.., T + 1, 3]."""
    return torch.cat([turn(x[..., 1:, :2] - x[..., :-1, :2], -x[..., :-1, 2]), x[..., 1:, 2:] - x[..., :-1, 2:]], -1)


def worse(u, slip, noise, deg):
    """The steps u [B, T, 3] as a robot senses them (drift.sensed): each part [B]."""
    B, T = u.shape[:2]
    d = u[..., :2].norm(dim=-1, keepdim=True)
    part = (d[..., 0].cumsum(1) / GROUND).long().clamp(max=63)
    e = [z.view(B, 1, 1) for z in (slip, noise, deg)]
    xy = u[..., :2] * (1 + e[0] * torch.randn(B, 64, device=u.device).gather(1, part)[..., None]) + e[1] * d * torch.randn(B, T, 2, device=u.device)
    return torch.cat([xy, u[..., 2:] + e[2] * math.pi / 180 * (d / 100).sqrt() * torch.randn(B, T, 1, device=u.device)], -1)


# ---- the mazes

def prepare():
    CACHE.mkdir(parents=True, exist_ok=True)
    man = json.loads((ROOT / "artifacts/maze_v2/manifest.json").read_text())["shards"]
    panel = np.load(Path.home() / ".cache/saccade_runs/20261223_maze_judge/panel/dev.npz")["mazes"]     # 0 to 47 small, 48 to 95 large
    jobs = {"dev": [(int(g), int(j)) for g, j in panel[1:25]], "fresh": [(int(g), int(j)) for g, j in np.r_[panel[25:37], panel[48:60]]], **{f"train-{s}": [(s, j) for j in range(24)] for s in SHARDS}}
    for name, which in jobs.items():
        if (CACHE / f"{name}.pt").exists():
            continue
        out, shard = {}, {g: torch.load(ROOT / "artifacts/maze_v2" / man[g]["file"], weights_only=False, mmap=True)["episodes"] for g in {g for g, _ in which}}
        for g, j in which:
            ep = shard[g][j]
            f, geo = ep["observations"][:].to(DEV), ep["geometry"][:].double()
            T = len(f)
            cell = f.reshape(T, 9, 7, 9, 7, 4).permute(0, 1, 3, 5, 2, 4).reshape(-1, 4, 7, 7).float()
            v, x, eye = geo[:, :12].reshape(T, 3, 4), geo[:, 12:336].reshape(T, 81, 4), geo[:, 336:339]
            way = torch.tensor(np.unwrap(torch.atan2(v[:, 2, 1], v[:, 2, 0]).numpy()))
            pose, col = torch.cat([eye[:, :2], way[:, None]], 1), f[..., :3].float() / 255
            got = dict(coarse=F.adaptive_avg_pool2d(cell, 3).round().byte().reshape(T, 81, 36), stats=torch.cat([col.mean((1, 2)), col.std((1, 2))], -1), pose=pose,
                       rel=torch.cat([turn(x[..., :2] - eye[:, None, :2], -way[:, None]), x[..., 2:3]], -1).float(), solid=x[..., 3] < 25)
            for k, z in got.items():
                out.setdefault(k, []).append(z.cpu())
        torch.save({k: torch.stack(z) for k, z in out.items()} | {"which": which}, CACHE / f"{name}.pt")
        print(name, flush=True)


class Eye(nn.Module):
    """The maze agent's coarse eye (saccade/model.py, Perception.periphery), as its pilot left it, or as an AP1 begins (blank)."""

    def __init__(self, kind):
        super().__init__()
        torch.manual_seed(1)
        self.light, self.p_layers, self.p_out = nn.Sequential(nn.Linear(6, 64), nn.GELU(), nn.Linear(64, 8)), nn.ModuleList([nn.Linear(36, 256), nn.Linear(256, 256)]), nn.Linear(256, 16)
        self.film = nn.ModuleList([nn.Linear(8, 512) for _ in range(2)])
        for f in self.film:
            nn.init.zeros_(f.weight), nn.init.zeros_(f.bias)
        if kind == "pilot":
            ck = torch.load(ROOT / "artifacts/saccade_asking_maze/p1_world1/ckpt_04.pt", weights_only=False, map_location="cpu", mmap=True)["model"]
            self.load_state_dict({k[len("perception."):]: z for k, z in ck.items() if k.startswith("perception.") and not k.startswith("perception.fovea")})

    @torch.no_grad()
    def forward(self, coarse, stats):
        out = lambda x: 3 * torch.tanh(F.layer_norm(x, x.shape[-1:]) / 3)
        v, h = out(self.light(stats)), coarse.float() / 127.5 - 1
        for layer, film in zip(self.p_layers, self.film):
            gain, shift = film(v).unsqueeze(-2).chunk(2, -1)
            h = F.gelu(layer(h)) * (1 + gain) + shift
        return out(self.p_out(h))


@torch.no_grad()
def guessed(z):
    """A set of mazes as an agent without a sense of distance has them: colours only. Its distances are those that Codex's small network reads from them (../20261228_sensed_place: learned from colours and short, noisy movements, without a label, on 96 of the
    training mazes): in the place of the sensed ones in what the eye gets, and in where each surface lies."""
    import optics, view_model
    net = view_model.Local("noisy").to(DEV).eval()
    net.load_state_dict(torch.load(HERE.parent / "20261228_sensed_place/run/noisy_2401_2400.pt", map_location=DEV, weights_only=True)["state"])
    (B, T), out = z["coarse"].shape[:2], []
    for rgb in z["coarse"][..., :27].flatten(0, 1).split(2048):
        d = net.distance(rgb.to(DEV).float().view(-1, 9, 9, 3, 3, 3).permute(0, 3, 1, 4, 2, 5).reshape(-1, 3, 27, 27) / 255)
        out.append(d.view(-1, 9, 3, 9, 3).transpose(2, 3).reshape(-1, 81, 9).cpu())
    d = torch.cat(out).view(B, T, 81, 9)
    code = ((d / .1).log() * (255 / math.log(1000))).clamp(0, 255).round().byte()                               # (as the corpus codes distances)
    return {**z, "coarse": torch.cat([z["coarse"][..., :27], code], -1), "rel": optics.rays(9, "cpu").flatten(1).T * d[..., 4, None], "solid": d[..., 4] < 25}


def mazes(names, eye, spread=None, sense="true"):
    """Looks (standardised by the training mazes' spread), cells, poses of many mazes, on the card. sense: the distances of what is seen, true or guessed."""
    got = [torch.load(CACHE / f"{n}.pt", weights_only=False) for n in names]
    got = [guessed(z) for z in got] if sense == "guessed" else got
    look = torch.cat([torch.cat([eye(z["coarse"][i].to(DEV), z["stats"][i].to(DEV).float()).half()[None] for i in range(len(z["pose"]))]) for z in got])
    if spread is None:
        some = look[:, ::20].float().flatten(0, 2)
        spread = some.mean(0), some.std(0) + 1e-2
    return dict(look=((look - spread[0].half()) / spread[1].half()), rel=torch.cat([z["rel"] for z in got]).to(DEV), solid=torch.cat([z["solid"] for z in got]).to(DEV),
                pose=torch.cat([z["pose"] for z in got]).to(DEV)), spread


# ---- the module

class Where(nn.Module):
    def __init__(self, codes=16, width=64):
        super().__init__()
        self.view = nn.Linear(codes, VIEWS * SIZE)
        with torch.no_grad():
            self.view.weight.copy_(torch.cat([nn.init.orthogonal_(torch.empty(SIZE, codes)) for _ in range(VIEWS)])), self.view.bias.zero_()
        self.cells = 12.                                                 # how many surfaces of a view it learned with (learn)
        R, H, full = ROUNDS, ASKED, lambda *v: nn.Parameter(torch.tensor(v).expand(ROUNDS, ASKED).clone())
        self.lean, self.sharp = nn.Parameter(torch.zeros(R, H, VIEWS)), full(math.log(8.), math.log(8.))
        self.fresh, self.sure, self.none = (nn.Parameter(torch.zeros(R, H)) for _ in range(3))
        self.reach = nn.Parameter(torch.tensor([[.2, .05, 1.], [.6, .1, 2.]]).log().expand(R, H, 3).clone())      # metres; a share of the depth; a share of the doubt
        self.cell = nn.Sequential(nn.Linear(9, 32), nn.GELU(), nn.Linear(32, 1))                                    # how much one surface's answer is worth
        self.moved = nn.Parameter(torch.tensor([.01, .05, .2, .003, .01, .02]).log())                               # what a step adds to the doubt
        self.hear, self.state = nn.Linear(ROUNDS + ASKED * 11 + 5, width), nn.GRU(width, width, batch_first=True)
        self.say = nn.Linear(width, ROUNDS * (ASKED + 2))
        nn.init.zeros_(self.say.weight), nn.init.zeros_(self.say.bias), nn.init.zeros_(self.cell[2].weight)
        nn.init.constant_(self.cell[2].bias, -2.)

    def code(self, look):
        return F.normalize(self.view(look.float()).unflatten(-1, (VIEWS, SIZE)), dim=-1, eps=1e-3).flatten(-2)

    def noise(self, u):
        """What the steps u [.., 3] add to the doubt: variances along and across [..], and of the heading [..]."""
        d2, s = u[..., :2].square().sum(-1), (2 * self.moved).exp()
        return s[0] + s[1] * d2 + s[2] * (d2 + 1e-9).sqrt() * .05, s[3] ** 1 + s[4] * (d2 + 1e-9).sqrt() * .05 + s[5] * u[..., 2].square()

    def ask(self, r, p, q, h, m, k, a, ok, bulk):
        """In each of G streams, Q surfaces at p [G, Q, 3] with codes q ask E memories at m [G, E, 3], codes k, facts a [G, E, 2]; h [G, Q, H]: 1 / (2 reach^2). -> [G, Q, H, 10]: found; the answer's place, its second moments, age, doubt; likeness."""
        like = torch.stack([x @ y.mT for x, y in zip(q.split(SIZE, -1), k.split(SIZE, -1))])                       # [views, G, Q, E]
        far = (p.square().sum(-1)[..., None] + m.square().sum(-1)[:, None] - 2 * p @ m.mT).clamp(min=0)
        base, out = m[..., :2], []
        table = torch.cat([m, base.square(), base[..., :1] * base[..., 1:], a], -1)
        share = self.lean[r].softmax(-1)
        for i in range(ASKED):
            alike = torch.einsum("v,vgqe->gqe", share[i], like)
            z = self.sharp[r, i].exp() * alike - h[..., i, None] * far + (bulk[:, None] - self.fresh[r, i] * a[..., 0] - self.sure[r, i] * a[..., 1])[:, None]
            z = z.masked_fill(~ok[:, None], -torch.inf)
            top = torch.logsumexp(z, -1)
            w = (z - top[..., None]).exp().nan_to_num(0.)
            out.append(torch.cat([torch.sigmoid(top - self.none[r, i])[..., None], w @ table, (w * alike).sum(-1, keepdim=True)], -1))
        return torch.stack(out, 2)

    def compare(self, r, x, P, seen, mem):
        """Round r, from the places x [B, T, 3] believed in, with their doubt P [B, T, 3, 3]: slope b [B, T, H, 3] and curvature C [B, T, H, 3, 3] of the fit, and what the answers say of themselves [B, T, H, 11]."""
        rel, q, on = seen
        p, depth = lay(rel, x), rel.norm(dim=-1)                                                                    # [B, T, C, 3]
        e, doubt = (2 * self.reach[r]).exp(), (P[..., 0, 0] + P[..., 1, 1]) / 2
        r2 = e[:, 0] + e[:, 1] * depth[..., None].square() + e[:, 2] * doubt[..., None, None]                       # [B, T, C, H]
        got = []
        for g in torch.arange(len(x)).split(4):
            args = r, p[g].flatten(1, 2), q[g].flatten(1, 2), .5 / r2[g].flatten(1, 2), *(z[g] for z in mem)
            got.append(checkpoint(self.ask, *args, use_reentrant=False) if torch.is_grad_enabled() else self.ask(*args))
        y = torch.cat(got).unflatten(1, p.shape[1:3])                                                               # [B, T, C, H, 10]
        found, at, (sxx, syy, sxy), age, was, like = y[..., 0], y[..., 1:4], y[..., 4:7].unbind(-1), y[..., 7], y[..., 8], y[..., 9]
        off = at - p[..., None, :]
        cxx, cyy, cxy = sxx - at[..., 0].square(), syy - at[..., 1].square(), sxy - at[..., 0] * at[..., 1]
        mid, half = (cxx + cyy) / 2, (cxx - cyy) / 2
        gap = (half.square() + cxy.square() + 1e-6 * r2.square()).sqrt()
        g1, g2 = (1 - (mid + gap) / r2).clamp(min=0), (1 - (mid - gap) / r2).clamp(min=0)                           # the curvature along the widest spread, and across it
        say = torch.stack([found, like, r2.log(), depth.log()[..., None].expand_as(found), age / 5, was, (mid / r2).clamp(max=3), off[..., :2].norm(dim=-1) / r2.sqrt(), off[..., 2].abs() / r2.sqrt()], -1)
        w = found * F.softplus(self.cell(say)[..., 0]) * on[..., None] / r2
        w = w * (self.cells / on.sum(2).clamp(min=1)).clamp(max=1)[..., None, None]                                 # surfaces of one view err together: more of them make it no surer than the ones it learned with
        a, d = (g1 + g2) / 2, (g1 - g2) / (2 * gap)
        hxx, hyy, hxy = w * (a + d * half), w * (a - d * half), w * d * cxy
        arm = turn(rel[..., :2], x[..., None, 2])
        jx, jy = -arm[..., 1, None], arm[..., 0, None]                                                              # how the point moves with the heading
        b = torch.stack([(w * off[..., 0]).sum(2), (w * off[..., 1]).sum(2), (w * (off[..., 0] * jx + off[..., 1] * jy)).sum(2)], -1)
        xt, yt = hxx * jx + hxy * jy, hxy * jx + hyy * jy
        C = torch.stack([torch.stack([hxx.sum(2), hxy.sum(2), xt.sum(2)], -1), torch.stack([hxy.sum(2), hyy.sum(2), yt.sum(2)], -1),
                         torch.stack([xt.sum(2), yt.sum(2), (xt * jx + yt * jy).sum(2)], -1)], -2)
        n, f = on.sum(2, keepdim=True).clamp(min=1), found * on[..., None]
        mean = lambda z: (f * z).sum(2) / f.sum(2).clamp(min=1e-3)
        jump = (invert(C + invert(P)[:, :, None]) @ b[..., None])[..., 0]
        body = torch.cat([turn(jump[..., :2], -x[..., None, 2]), jump[..., 2:]], -1)
        size = torch.stack([P[..., 0, 0], P[..., 1, 1], P[..., 2, 2]], -1).sqrt()[:, :, None]
        tell = torch.cat([torch.stack([f.sum(2) / n, mean(like), mean(age) / 5, mean(was), mean(off[..., :2].norm(dim=-1))], -1), body.abs().clamp(max=4), (body / size).abs().clamp(max=20).log1p()], -1)
        return b, C, tell

    def follow(self, x0, P0, u, proof=None, more=None):
        """The path from x0 [B, 3] with its doubt P0 by the steps u [B, T, 3], weighed at each step against what sight proves: (b, C) [B, T, 3 ..] found from the places `at`. more [B, T, 2]: added doubt. -> places and doubts, after and before sight.
        The Kalman filter around the path `at`, all steps at once: an associative scan (Sarkka and Garcia-Fernandez 2021, arXiv 1905.13002). walked() is its reference, step by step."""
        (along, spin), T = self.noise(u), u.shape[1]
        add = torch.stack([along, along, spin], -1) + (0 if more is None else more[..., [0, 0, 1]])
        Q = torch.diag_embed(add)
        b, L, at = proof if proof is not None else (torch.zeros_like(u), torch.zeros_like(Q), count(x0, u)[:, 1:])
        was = torch.cat([x0[:, None], at[:, :-1]], 1)
        v = turn(u[..., :2], was[..., 2])
        A_ = torch.eye(3, device=u.device, dtype=u.dtype).expand_as(Q).clone()                                      # how an error of the place before becomes one of the place now
        A_[..., 0, 2], A_[..., 1, 2] = -v[..., 1], v[..., 0]
        c = torch.cat([was[..., :2] + v, was[..., 2:] + u[..., 2:]], -1) - at                                       # where the step leads, from `at`
        I, up = torch.eye(3, device=u.device, dtype=u.dtype), lambda z: z[..., None]
        K = undo(I + Q @ L)
        A, m, S, n, J = K @ A_, K @ (up(c) + Q @ up(b)), K @ Q, A_.mT @ K.mT @ (up(b) - L @ up(c)), A_.mT @ K.mT @ L @ A_
        P1 = A_[:, :1] @ P0[:, None] @ A_[:, :1].mT + Q[:, :1]                                                      # the first step starts from what was believed before the stretch
        K1 = undo(I + P1 @ L[:, :1])
        A, m, S = (torch.cat([first, z[:, 1:]], 1) for first, z in ((A[:, :1] * 0, A), (K1 @ (up(c[:, :1]) + P1 @ up(b[:, :1])), m), (K1 @ P1, S)))
        n, J = (torch.cat([z[:, :1] * 0, z[:, 1:]], 1) for z in (n, J))
        far = 1
        while far < T:                                                                                              # each step takes in the `far` steps before the ones it holds
            (Ai, mi, Si, ni, Ji), (Aj, mj, Sj, nj, Jj) = ([z[:, :-far] for z in (A, m, S, n, J)], [z[:, far:] for z in (A, m, S, n, J)])
            K = undo(I + Si @ Jj)
            AK = Aj @ K
            new = AK @ Ai, AK @ (mi + Si @ nj) + mj, AK @ Si @ Aj.mT + Sj, Ai.mT @ K.mT @ (nj - Jj @ mi) + ni, Ai.mT @ K.mT @ Jj @ Ai + Ji
            A, m, S, n, J = (torch.cat([z[:, :far], y], 1) for z, y in zip((A, m, S, n, J), new))
            far *= 2
        S = (S + S.mT) / 2
        e, E = torch.cat([m[:, :1] * 0, m[:, :-1]], 1), torch.cat([P0[:, None], S[:, :-1]], 1)
        return at + m[..., 0], S, at + (A_ @ e)[..., 0] + c, A_ @ E @ A_.mT + Q

    def walked(self, x0, P0, u, proof, more=None):
        """follow(), one step after the other."""
        (along, spin), (b, L, at), out, e, P = self.noise(u), proof, [], torch.zeros_like(x0), P0
        for t in range(u.shape[1]):
            was = at[:, t - 1] if t else x0
            v = turn(u[:, t, :2], was[:, 2])
            J = torch.eye(3, device=u.device, dtype=u.dtype).repeat(len(x0), 1, 1)
            J[:, 0, 2], J[:, 1, 2] = -v[:, 1], v[:, 0]
            e = (J @ e[..., None])[..., 0] + torch.cat([was[:, :2] + v, was[:, 2:] + u[:, t, 2:]], -1) - at[:, t]
            P = J @ P @ J.mT + torch.diag_embed(torch.stack([along[:, t], along[:, t], spin[:, t]], -1) + (0 if more is None else more[:, t][:, [0, 0, 1]]))
            before = at[:, t] + e, P
            P = invert(invert(P) + L[:, t])
            e = e + (P @ (b[:, t] - (L[:, t] @ e[..., None])[..., 0])[..., None])[..., 0]
            out.append((at[:, t] + e, P, *before))
        return [torch.stack(z, 1) for z in zip(*out)]

    def forward(self, x0, P0, u, seen, mem, state=None):
        """-> per round (places, doubts, places before sight, doubts before sight, trust); and the judge's state."""
        x, P, bx, bP = self.follow(x0, P0, u)
        outs, now = [], []
        for r in range(ROUNDS):
            b, C, tell = self.compare(r, x.detach(), P.detach(), seen, mem)
            size = torch.stack([(P[..., 0, 0] + P[..., 1, 1]) / 2, P[..., 2, 2]], -1).detach().log() / 4
            s = self.hear(torch.cat([F.one_hot(torch.full(u.shape[:2], r, device=u.device), ROUNDS).float(), tell.flatten(2), u, size], -1))
            y, h = self.state(F.gelu(s), None if state is None else state[r])
            now.append(h.detach())
            y = self.say(y).unflatten(-1, (ROUNDS, ASKED + 2))[..., r, :]            # (at first it counts on its steps: hardly any trust)
            trust, more = torch.sigmoid(y[..., :ASKED] - 3), F.softplus(y[..., ASKED:] - 5).square() * torch.tensor([1., .05], device=u.device)
            proof = (trust[..., None] * b).sum(2), (trust[..., None, None] * C).sum(2), x.detach()
            x, P, bx, bP = self.follow(x0, P0, u, proof, more)
            outs.append((x, P, bx, bP, trust))
        return outs, now


@torch.no_grad()
def carried_back(x, P, bx, bP, u):
    """Where a path was, once its end is known: Rauch, Tung and Striebel's smoother over what follow() found, places x and doubts P after sight, bx and bP before it, along the steps u (all [B, T, ..], u[t] leading to x[t]). Nothing is asked again."""
    x, P = x.double().clone(), P.double().clone()
    bx, bP, u = bx.double(), bP.double(), u.double()
    for t in range(x.shape[1] - 2, -1, -1):
        v = turn(u[:, t + 1, :2], x[:, t, 2])
        A = torch.eye(3, device=x.device, dtype=x.dtype).repeat(len(x), 1, 1)
        A[:, 0, 2], A[:, 1, 2] = -v[:, 1], v[:, 0]
        G = P[:, t] @ A.mT @ invert(bP[:, t + 1])
        x[:, t] += (G @ (x[:, t + 1] - bx[:, t + 1])[..., None])[..., 0]
        P[:, t] += G @ (P[:, t + 1] - bP[:, t + 1]) @ G.mT
    return x, (P + P.mT) / 2


def undo(A):
    """The inverse of any 3 x 3 matrices, written out."""
    x, y, z = A.unbind(-1)                                               # the columns
    rows = torch.stack([torch.linalg.cross(y, z), torch.linalg.cross(z, x), torch.linalg.cross(x, y)], -2)
    return rows / (x * rows[..., 0, :]).sum(-1)[..., None, None]


def invert(A):
    """The inverse of symmetric 3 x 3 matrices, written out."""
    a, b, c, d, e, f = A[..., 0, 0], A[..., 0, 1], A[..., 0, 2], A[..., 1, 1], A[..., 1, 2], A[..., 2, 2]
    x, y, z = d * f - e * e, c * e - b * f, b * e - c * d
    det = (a * x + b * y + c * z).clamp(min=1e-20)
    u, v, w = a * f - c * c, b * c - a * e, a * d - b * b
    return torch.stack([torch.stack([x, y, z], -1), torch.stack([y, u, v], -1), torch.stack([z, v, w], -1)], -2) / det[..., None, None]


def miss(x, P, true):
    """How badly a place and its doubt foresee where it was (Student's tails), in nats."""
    e, A = (true - x), invert(P)
    m = (e[..., None, :] @ A @ e[..., None])[..., 0, 0]
    return .5 * (NU + 3) * torch.log1p(m / NU) + .5 * torch.linalg.det(P.double()).clamp(min=1e-30).log().float()


# ---- losing itself on purpose

@torch.no_grad()
def practise(data, net, B, rows, cells, teacher):
    """B stretches of STEPS frames, each in another maze: from some moment t0 before them the movement is made worse. -> what follow and compare need, and the true answers."""
    M, dev = len(data["pose"]), DEV
    i, s = torch.randint(M, (B,), device=dev), torch.randint(OLD, 1001 - STEPS, (B,), device=dev)
    log = lambda lo, hi: torch.exp(torch.rand(B, device=dev) * math.log(hi / lo) + math.log(lo))
    x = data["pose"][i]
    if teacher == "drifting":                                            # nobody feels its movement exactly: all that this agent knows of its walk is as a poor robot senses it
        x = count(x[:, 0], worse(steps(x), *(torch.full((B,), v, device=dev, dtype=x.dtype) for v in (.05, .05, 5.))))
    u, lane, t = steps(x), torch.arange(B, device=dev), torch.arange(1000, device=dev)
    ago = torch.exp(torch.rand(B, device=dev) * s.log()).long()
    t0, fine = s - ago, torch.rand(B, device=dev) < .2                   # one in five feels its movement as it is
    bad = worse(u, log(.005, .1) * ~fine, log(.005, .1) * ~fine, log(.5, 10.) * ~fine)
    slip, when = torch.rand(B, device=dev) < .2, t0 + (torch.rand(B, device=dev) * (s + STEPS - t0)).long()        # one in five slips once without feeling it
    way, far = torch.rand(B, device=dev) * 2 * math.pi, log(.1, 2.) * slip
    bad[lane, when.clamp(max=999)] += torch.stack([far * way.cos(), far * way.sin(), far * .15 * torch.randn(B, device=dev)], -1)
    since = t[None] >= t0[:, None]
    believed = count(x[:, 0], torch.where(since[..., None], bad, u))
    # the doubt it would have had when it filed each row: what its own steps had added since t0
    along, spin = net.noise(u.float())
    va, vs = ((z * since).cumsum(1) for z in (along, spin))
    gone = (believed[:, 1:, :2] - believed[lane, t0, None, :2]).float().square().sum(-1)
    pos = F.pad(va + vs * gone / 3, (1, 0)) + 4e-4
    ang = F.pad(vs, (1, 0)) + 1e-5
    # what it may ask: surfaces of the rows before the stretch, drawn at random, filed where it then believed itself to be
    row, cell = (torch.rand(B, rows, device=dev) * s[:, None]).long(), torch.randint(81, (B, rows), device=dev)
    ii = i[:, None]
    m = lay(data["rel"][ii, row, cell][:, :, None].double(), believed[lane[:, None], row])[:, :, 0]
    mid = believed[lane, s - 1, :2]                                      # (coordinates from here: single precision)
    m = torch.cat([m[..., :2] - mid[:, None], m[..., 2:]], -1).float()
    a = torch.stack([(s[:, None] - row).float().log(), .5 * pos[lane[:, None], row].log()], -1)
    # what it sees: some surfaces of each frame
    at = s[:, None] + torch.arange(STEPS, device=dev)
    solid = data["solid"][ii, at]
    some = (torch.rand(solid.shape, device=dev) + solid).topk(cells, -1).indices
    pick = lambda z: z[ii, at].gather(2, some[..., None].expand(-1, -1, -1, z.shape[-1]))
    start = torch.cat([mid * 0, believed[lane, s - 1, 2:]], -1).float()
    true = torch.cat([x[lane[:, None], at][..., :2] - mid[:, None], x[lane[:, None], at][..., 2:]], -1).float()
    P0 = torch.diag_embed(torch.stack([pos[lane, s - 1], pos[lane, s - 1], ang[lane, s - 1]], -1))
    felt = torch.where(since[..., None], bad, u)[lane[:, None], at - 1].float()
    bulk = (s * 81 / rows).log()
    return dict(x0=start, P0=P0, u=felt, rel=pick(data["rel"]), look=pick(data["look"]), on=solid.gather(2, some), m=m, mlook=data["look"][ii, row, cell], a=a, ok=data["solid"][ii, row, cell], bulk=bulk, true=true)


class Lives:
    """B lives in step, each through a whole maze, STEPS frames at a time, as AP1's streams: what a stretch may ask is every moment before it, filed where the agent then believed itself to be. x [B, 1001, 3]: the places as its movement tells them (the
    teacher); u [B, 1000, 3]: the steps as it senses them here."""

    def __init__(self, data, i, x, u, at=0):
        B, self.data, self.i, self.x, self.u, self.s = len(i), data, i, x, u, at
        self.path, self.var = x.clone(), torch.full(x.shape[:2], 4e-4, device=x.device)
        self.filed = self.path                                           # where the memories lie: where it believed itself to be (walk's own=0: where it was)
        self.P, self.judge = torch.diag_embed(torch.tensor([4e-4, 4e-4, 1e-5], device=x.device).expand(B, 3)), None
        self.doubt = self.P[:, None].repeat(1, x.shape[1], 1, 1)

    def stretch(self, net, rows, cells, n=STEPS, looks=None, old=True, draw=None):
        """The next n frames -> what net needs, and the true places. looks: the looks that memories keep, if not their own; old: may it ask moments from more than OLD steps before the stretch."""
        B, s, dev = len(self.i), self.s, self.x.device
        lo = 0 if old else max(0, s + 1 - OLD)
        ii, lane = self.i[:, None], torch.arange(B, device=dev)[:, None]
        row, cell = lo + (torch.rand(B, rows, device=dev, generator=draw) * (s + 1 - lo)).long(), torch.randint(81, (B, rows), device=dev, generator=draw)
        mid = self.path[:, s, None, :2]
        m = lay(self.data["rel"][ii, row, cell][:, :, None].double(), self.filed[lane, row])[:, :, 0]
        a = torch.stack([(s + 1 - row).float().log(), .5 * self.var[lane, row].log()], -1)
        at = torch.arange(s + 1, s + 1 + n, device=dev)
        solid = self.data["solid"][ii, at]
        some = (torch.rand(solid.shape, device=dev, generator=draw) + solid).topk(cells, -1).indices
        pick = lambda z: z[ii, at].gather(2, some[..., None].expand(-1, -1, -1, z.shape[-1]))
        here = lambda x: torch.cat([x[..., :2] - mid, x[..., 2:]], -1).float()      # (coordinates from where it is: single precision)
        self.now, self.mid = at, mid
        return dict(x0=here(self.path[:, s, None])[:, 0], P0=self.P, u=self.u[:, at - 1].float(), rel=pick(self.data["rel"]), look=pick(self.data["look"]), on=solid.gather(2, some), m=here(m),
                    mlook=(self.data["look"] if looks is None else looks)[ii, row, cell], a=a, ok=self.data["solid"][ii, row, cell], bulk=torch.full((B,), math.log(max((s + 1 - lo) * 81 / rows, 1.)), device=dev), true=here(self.x[:, at]))

    @torch.no_grad()
    def lived(self, out, judge):
        """The stretch is over: its moments are filed where the last round put them."""
        x, P = out[0].detach(), out[1].detach()
        self.path[:, self.now], self.var[:, self.now] = torch.cat([x[..., :2].double() + self.mid, x[..., 2:].double()], -1), (P[..., 0, 0] + P[..., 1, 1]) / 2
        self.P, self.judge, self.s = P[:, -1], judge, int(self.now[-1])
        self.doubt[:, self.now] = P

    @torch.no_grad()
    def again(self, net, a, rows, cells, draw, n=STEPS):
        """REPLAY (after the plan, RESULTS.md): the moments between rows a and b = a + n are lived again, with all that is remembered by now except themselves: forwards from where a lies, and backwards from where b lies. The two are
        weighed by their doubts (the way back before sight: nothing is seen twice), and the moments are filed anew where that puts them. The same module, the same questions."""
        B, dev, b, lane = len(self.i), self.x.device, a + n, torch.arange(len(self.i), device=self.x.device)[:, None]
        ii, others = self.i[:, None], self.s - n                         # rows 0 to s, but for a to b
        if others <= 0:
            return
        row = (torch.rand(B, rows, device=dev, generator=draw) * others).long()
        row, cell, mid = row + (row >= a) * (n + 1), torch.randint(81, (B, rows), device=dev, generator=draw), self.path[:, a, None, :2]
        here = lambda x: torch.cat([x[..., :2] - mid, x[..., 2:]], -1).float()
        m = here(lay(self.data["rel"][ii, row, cell][:, :, None].double(), self.path[lane, row])[:, :, 0])
        facts = torch.stack([torch.where(row < a, a + 1 - row, row - b + 1).float().log(), .5 * self.var[lane, row].log()], -1)
        mem = m, net.code(self.data["look"][ii, row, cell]), facts, self.data["solid"][ii, row, cell], torch.full((B,), math.log(max(others * 81 / rows, 1.)), device=dev)
        got = []
        for at, start, u in ((torch.arange(a + 1, b, device=dev), a, self.u[:, a:b - 1]), (torch.arange(b - 1, a, -1, device=dev), b, back(self.u[:, a + 1:b]).flip(1))):
            solid = self.data["solid"][ii, at]
            some = (torch.rand(solid.shape, device=dev, generator=draw) + solid).topk(cells, -1).indices
            pick = lambda z: z[ii, at].gather(2, some[..., None].expand(-1, -1, -1, z.shape[-1]))
            seen, out = (pick(self.data["rel"]), net.code(pick(self.data["look"])), solid.gather(2, some)), []
            for g in torch.arange(B, device=dev).split(4):
                out.append(net(here(self.path[:, start, None])[g, 0], self.doubt[g, start], u[g].float(), tuple(z[g] for z in seen), tuple(z[g] for z in mem))[0][-1])
            got.append([torch.cat(z) for z in zip(*out)])
        (x, P, *_), (_, _, y, Q, _) = got
        y, Q = y.flip(1), Q.flip(1)
        A, C = invert(P), invert(Q)
        S = invert(A + C)
        x = (S @ (A @ x[..., None] + C @ y[..., None]))[..., 0]
        now = slice(a + 1, b)
        self.path[:, now], self.doubt[:, now], self.var[:, now] = torch.cat([x[..., :2].double() + mid, x[..., 2:].double()], -1), S, (S[..., 0, 0] + S[..., 1, 1]) / 2


def lost(z, u):
    """A lesson that needs no true place (teacher "own"): in half of the lives of a stretch z (Lives.stretch), the agent is displaced on purpose, by up to 2 m and 20 degrees, and senses its steps u worse than they were recorded. The answer: where it
    believed itself to be, and on by the recorded steps. Half of those know that they are lost: their doubt says by how much. -> which lives, the answers, and z as they get it."""
    B, dev = len(u), u.device
    log = lambda lo, hi: torch.exp(torch.rand(B, device=dev) * math.log(hi / lo) + math.log(lo))
    who, know = torch.rand(B, device=dev) < .5, torch.rand(B, device=dev) < .5
    far, way, spin = log(.05, 2.), torch.rand(B, device=dev) * 2 * math.pi, log(.5, 20.) * math.pi / 180
    off = torch.stack([far * way.cos(), far * way.sin(), spin * torch.randn(B, device=dev)], -1) * who[:, None]
    bad = worse(u, log(.005, .1) * who, log(.005, .1) * who, log(.5, 10.) * who)
    more = torch.diag_embed(torch.stack([far.square() / 2, far.square() / 2, spin.square()], -1)) * (who & know)[:, None, None]
    return who, count(z["x0"], u)[:, 1:], {**z, "x0": z["x0"] + off, "P0": z["P0"] + more, "u": bad}


def begun(data, B, teacher):
    """B new lives in training mazes: how well each senses its movement is drawn anew; one in five feels it as it is; one in three slips once without feeling it."""
    dev, dtype = DEV, torch.float64
    i, log = torch.randint(len(data["pose"]), (B,), device=dev), lambda lo, hi: torch.exp(torch.rand(B, device=dev) * math.log(hi / lo) + math.log(lo))
    x = data["pose"][i]
    if teacher in ("drifting", "own"):
        x = count(x[:, 0], worse(steps(x), *(torch.full((B,), v, device=dev, dtype=dtype) for v in (.05, .05, 5.))))
    if teacher == "own":                                                 # it lives by its movement as it was recorded, which drifts
        return Lives(data, i, x, steps(x))
    fine, slip = torch.rand(B, device=dev) < .2, torch.rand(B, device=dev) < .33
    u = worse(steps(x), log(.005, .1) * ~fine, log(.005, .1) * ~fine, log(.5, 10.) * ~fine)
    way, far = torch.rand(B, device=dev) * 2 * math.pi, log(.1, 2.) * slip
    u[torch.arange(B, device=dev), torch.randint(65, 1000, (B,), device=dev)] += torch.stack([far * way.cos(), far * way.sin(), far * .15 * torch.randn(B, device=dev)], -1)
    return Lives(data, i, x, u)


def learn(name, eye="pilot", teacher="exact", updates=4000, seed=0, batch=16, rows=2048, cells=12, lr=3e-3, shards=len(SHARDS), lives=1500, sense="true"):
    """Until update `lives` it practises on stretches drawn anywhere, among memories filed where it truly was until it lost itself (as in an AP1 whose places are exact); from then on it lives whole lives by its own places, in groups of four that began
    at different times."""
    data, spread = mazes([f"train-{s}" for s in SHARDS[:int(shards)]], Eye(eye).to(DEV), sense=sense)
    torch.cuda.empty_cache(), torch.cuda.reset_peak_memory_stats()
    torch.manual_seed(int(seed))
    net, updates, log = Where().to(DEV), int(updates), []
    opt = torch.optim.AdamW(net.parameters(), float(lr), weight_decay=1e-3)
    tic, keep, on = time.time(), {}, []
    for n in range(updates + 1):
        if n in (0, 250, 500, 1000, 1500, 2000, 2500, 3000, updates):
            keep[n] = {k: z.detach().cpu().clone() for k, z in net.state_dict().items()}
            torch.save(dict(nets=keep, spread=spread, eye=eye, teacher=teacher, sense=sense, log=log), CACHE / f"{name}.pt")
        if n == updates:
            break
        for g in opt.param_groups:
            g["lr"] = float(lr) * min(1., (n + 1) / 100) * (.05 + .95 * .5 * (1 + math.cos(math.pi * n / updates)))
        if n >= int(lives):
            for g in range(4 * (not on)):                                # at first, lives already under way: up to there it knew where it was
                on.append(begun(data, int(batch) // 4, teacher))
                on[g].s = 4 * g * STEPS
            for g in range(4):
                if on[g].s + STEPS > 1000:
                    on[g] = begun(data, int(batch) // 4, teacher)
            group = [g.stretch(net, int(rows), int(cells)) for g in on]
            z, judge = {k: torch.cat([p[k] for p in group]) for k in group[0]}, None
            if teacher == "own":
                given = z["x0"], z["P0"], z["u"]
                who, answer, z = lost(z, z["u"])
                z["true"] = answer                                       # (Lives gave the count since the life began, which drifts)
            if any(g.judge is not None for g in on):
                judge = [torch.cat([torch.zeros(1, int(batch) // 4, net.state.hidden_size, device=DEV) if g.judge is None else g.judge[r] for g in on], 1) for r in range(ROUNDS)]
        else:
            z, judge = practise(data, net, int(batch), int(rows), int(cells), teacher), None
        outs, state = net(z["x0"], z["P0"], z["u"], (z["rel"], net.code(z["look"]), z["on"]), (z["m"], net.code(z["mlook"]), z["a"], z["ok"], z["bulk"]), judge)
        lesson = lambda v: v.mean() if teacher != "own" else (v * who[:, None]).sum() / (who.sum().clamp(min=1) * v.shape[1])
        loss = sum(lesson(miss(o[0], o[1], z["true"]) + miss(o[2], o[3], z["true"])) for o in outs) / ROUNDS
        opt.zero_grad(set_to_none=True), loss.backward()
        size = nn.utils.clip_grad_norm_(net.parameters(), 1.)
        if size.isfinite():
            opt.step()
        with torch.no_grad():
            whose, filed, blind = slice(None) if teacher != "own" else who, outs[-1][:2], net.follow(z["x0"], z["P0"], z["u"])[0]
            off = lambda x: (x[whose][:, 16:, :2] - z["true"][whose][:, 16:, :2]).norm(dim=-1)
            log.append([float(loss), float(off(blind).mean()), *(float(off(o[0]).mean()) for o in outs), float(off(outs[-1][0]).median()), float(outs[-1][4].mean())])
            if teacher == "own":                                         # whoever was lost on purpose goes on as if it hadn't been: from where it believed itself to be, by the recorded steps
                filed = [torch.where(who.view(-1, *[1] * (x.ndim - 1)), y, x) for x, y in zip(filed, (z["true"], net.follow(*given)[1]))]
                state = [torch.where(who[None, :, None], torch.zeros_like(h) if judge is None else judge[r], h) for r, h in enumerate(state)]
            for g, one in enumerate(on):
                part = slice(g * int(batch) // 4, (g + 1) * int(batch) // 4)
                one.lived([q[part] for q in filed], [h[:, part].contiguous() for h in state])
        if n % 100 == 0:
            print(n, f"{time.time() - tic:.0f}s", " ".join(f"{v:.3f}" for v in np.mean(log[-100:], 0)), f"{torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GiB", flush=True)


# ---- walking on it

@torch.no_grad()
def walk(name, looks="own", old=1, robot="poor", slip=0, at=None, sight=1, rows=8192, own=1, stretch=STEPS, replay=0, order="random", panel="dev", cells=81, late=0, sense=None):    # order: random|recent
    """The 24 mazes of the earlier tests lived at once, with the drift of often.py, by the very code that it learned with: each stretch asks the moments before it, and every moment is filed where the agent then believes itself to be, and never moved."""
    import drift
    ck = torch.load(CACHE / f"{name}.pt", weights_only=False, map_location=DEV)
    net = Where().to(DEV)
    net.load_state_dict(ck["nets"][int(at) if at else max(ck["nets"])])
    sense = sense or ck.get("sense", "true")
    data, _ = mazes([panel], Eye(ck["eye"]).to(DEV), ck["spread"], sense)
    true, B, dice = data["pose"], len(data["pose"]), torch.Generator(DEV).manual_seed(2)
    if robot == "none":
        u = steps(true)
    else:
        u = torch.stack([torch.tensor(drift.sensed(true[i].cpu().numpy(), drift.ROBOTS[robot], np.random.default_rng([7, i + 1 + 100 * (panel == "fresh")]))) for i in range(B)]).to(DEV)
    if float(slip):                                                      # a slip that it doesn't feel, at step 500
        w = torch.tensor(np.random.default_rng(5).uniform(0, 2 * np.pi, B), device=DEV)
        u[:, 500] += torch.stack([float(slip) * w.cos(), float(slip) * w.sin(), .15 * float(slip) * w.sin().sign()], -1)
    other = None
    if looks == "wrong":                                                 # the looks that memories keep belong to other surfaces of the same frame
        other = data["look"].gather(2, torch.rand(B, 1001, 81, device=DEV, generator=dice).argsort(-1)[..., None].expand_as(data["look"]))
    stretch = int(stretch)                                               # (what limits it: own=0, its memories lie where it truly was; stretch: how many frames are asked at once, before their moments can be asked)
    life, sigma, trust = Lives(data, torch.arange(B, device=DEV), true, u), torch.zeros(B, 1001, 2, device=DEV), torch.zeros(B, 1001, ASKED, device=DEV)
    if not int(own):
        life.filed = true
    life.path[:, 1:] = torch.nan                                         # (nothing may read a place before it is lived)
    was, past, lived = [], [], torch.zeros_like(true)                              # where all memories lay at each stretch's start; where it believed itself to be when it lived each moment
    while life.s < 1000:
        n = min(stretch, 1000 - life.s)
        was.append(life.path.cpu().numpy().copy())
        z = life.stretch(net, int(rows), int(cells), n, other, bool(int(old)), dice)
        if int(sight):
            got = [net(z["x0"][g], z["P0"][g], z["u"][g], (z["rel"][g], net.code(z["look"][g]), z["on"][g]), (z["m"][g], net.code(z["mlook"][g]), z["a"][g], z["ok"][g], z["bulk"][g]),
                       None if life.judge is None else [h[:, g].contiguous() for h in life.judge]) for g in torch.arange(B, device=DEV).split(1)]
            out, judge = [torch.cat(q) for q in zip(*(o[-1] for o, _ in got))], [torch.cat(h, 1) for h in zip(*(j for _, j in got))]
            trust[:, life.now] = out[4]
        else:
            out, judge = net.follow(z["x0"], z["P0"], z["u"]), None
        sigma[:, life.now] = torch.stack([(out[1][..., 0, 0] + out[1][..., 1, 1]) / 2, out[1][..., 2, 2]], -1).sqrt()
        life.lived(out, judge)
        lived[:, life.now] = life.path[:, life.now]
        if int(late):                                                    # what the last `late` stretches' end reveals is carried back along them, before their moments are left alone
            shift = lambda q: torch.cat([q[..., :2].double() + life.mid, q[..., 2:].double()], -1)
            past = (past + [(shift(out[0]), out[1], shift(out[2]), out[3], z["u"], life.now)])[-int(late):]
            *found, those = (torch.cat(q, 0 if k == 5 else 1) for k, q in enumerate(zip(*past)))
            (x, P), those = carried_back(*found), those[:-1]
            life.path[:, those], life.doubt[:, those], life.var[:, those] = x[:, :-1], P[:, :-1].float(), ((P[:, :-1, 0, 0] + P[:, :-1, 1, 1]) / 2).float()
        for k in range(int(replay)):                                     # between two stretches of life, `replay` stretches of its past
            far = life.s - STEPS
            low = 0 if order == "random" else max(0, far - STEPS)       # (recent: only among the last 128 steps)
            life.again(net, low + int(torch.randint(far - low + 1, (1,), device=DEV, generator=dice)), int(rows), min(24, int(cells)), dice)
    tag = "-".join([name, looks, "old" if int(old) else "recent", robot] + ([f"slip{slip}"] if float(slip) else []) + ([f"at{at}"] if at else []) + ([] if int(sight) else ["blind"]) + ([] if int(own) else ["truemap"]) + ([f"stretch{stretch}"] if stretch != STEPS else []) + ([f"rows{rows}"] if int(rows) != 8192 else []) + ([f"cells{cells}"] if int(cells) != 81 else []) + ([f"replay{replay}{order}"] if int(replay) else []) + ([f"late{late}"] if int(late) else []) + ([] if sense == "true" else [sense]) + ([panel] if panel != "dev" else []))
    lived[:, 0] = true[:, 0]
    np.savez_compressed(CACHE / f"walk-{tag}.npz", path=lived.cpu().numpy(), was=np.stack(was), last=life.path.cpu().numpy(), stretch=stretch, true=true.cpu().numpy(), sigma=sigma.cpu().numpy(), trust=trust.cpu().numpy())
    say(tag)


def score(tag):
    """Per maze 5 to 24 (or the 24 fresh ones: 12 small, 12 large): old memories within 25 and 50 cm (%), as in often.py; how far off it is (metres), the heading (degrees), over steps 200 to 1000; and how often it is within one and two of its own doubts."""
    import often
    z, out, fresh = np.load(CACHE / f"walk-{tag}.npz"), [], tag.endswith("fresh")
    which = range(1, 25) if fresh else range(5, 25)
    if not hasattr(score, "seen"):
        score.seen = {}
    if (fresh, which[0]) not in score.seen:
        got = torch.load(CACHE / "fresh.pt", weights_only=False) if fresh else None
        for n in which:
            true, rel, solid = (got[k][n - 1].numpy().astype(t) for k, t in (("pose", np.float64), ("rel", np.float64), ("solid", bool))) if fresh else often.life(n)[:3]
            score.seen[fresh, n] = rel, solid, often.before(true, rel, solid, .25)
    for n in which:
        rel, solid, prior = score.seen[fresh, n]
        x, true, sd = z["path"][n - 1], z["true"][n - 1], z["sigma"][n - 1]
        (t, c) = np.nonzero((prior[0] >= 0) & (np.arange(1001)[:, None] >= 200) & (np.arange(1001)[:, None] % 10 == 0))
        old = z["was"][(t - 1) // int(z["stretch"]), n - 1, prior[0, t, c]] if "was" in z else x[prior[0, t, c]]     # where that memory lay when it was looked for
        d = np.linalg.norm(often.lay(rel[t, c][:, None], x[t])[:, 0] - often.lay(rel[prior[0, t, c], prior[1, t, c]][:, None], old)[:, 0], axis=1)
        e = np.linalg.norm(x[:, :2] - true[:, :2], axis=1)
        turn_ = np.degrees(np.abs((x[:, 2] - true[:, 2] + np.pi) % (2 * np.pi) - np.pi))
        out.append([100 * (d < .25).mean(), 100 * (d < .5).mean(), e[200:].mean(), np.median(e[200:]), turn_[200:].mean(), 100 * (e[200:] < 1.515 * sd[200:, 0]).mean(), 100 * (e[200:] < 2.45 * sd[200:, 0]).mean(), e[505:556].mean(), e[700:].mean()])
    return np.array(out)


def say(*tags):
    names = "within 25 cm %", "within 50 cm %", "off, m", "median m", "heading", "in 68% ring", "in 95% ring", "off 505-555", "off 700+"
    for tag in tags:
        whole = score(tag)
        for part, v in ((("", whole),) if len(whole) == 20 else ((" small", whole[:12]), (" large", whole[12:]))):
            draw = np.random.default_rng(0).integers(len(v), size=(4000, len(v)))
            lo, hi = np.percentile(v[draw].mean(1), [2.5, 97.5], axis=0)
            print(f"{tag + part:58s}" + "  ".join(f"{n} {m:.2f} [{a:.2f}, {b:.2f}]" for n, m, a, b in zip(names, v.mean(0), lo, hi)), flush=True)


if __name__ == "__main__":
    if DEV == "cuda":
        torch.cuda.set_per_process_memory_fraction(.85)
    what, *args = sys.argv[1:]
    options = dict(a.split("=") for a in args if "=" in a)
    names = [a for a in args if "=" not in a]
    {"prepare": prepare, "learn": learn, "walk": walk, "table": lambda *n: say(*(n or sorted(p.stem[5:] for p in CACHE.glob("walk-*.npz"))))}[what](*names, **options)
