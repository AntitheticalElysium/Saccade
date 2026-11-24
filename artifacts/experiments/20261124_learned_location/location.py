"""Decision 6's locked design, the location stage (stage A of PLAN.md), and its gates.

The parts:
- a running calibration of the sensor from the agent's own correspondences under sensed motion;
- the motion model (a mixture density network taught by the motion sense);
- the position code (commuting rotations with learned frequencies over the path-integrated displacement);
- recognition, propose then verify (amended 11-24): a learned key of the whole view proposes candidate views; a
  learned, bounded per-cell code scores every alignment of each with the current view, with a "none of these" answer;
- the gate: whether to accept the verified match; an accepted match moves the code by its precision relative to the
  path-integrated estimate's;
- the estimator (batch.BatchMemory, on the GPU): path integration, recognition, correction accepted over three frames,
  repair along the trail, a fresh trail when lost.

The calibration, the motion model and the code are the first stage A's (run/location.pt), reused unchanged; the
recognition parts and the gate are trained here (run/location_v2.pt).

Simulator positions enter only as the declared motion sensor (their difference) and in scoring.

    LOC_DEVICE=cuda JAX_PLATFORMS=cpu .venv/bin/python -m artifacts.experiments.20261124_learned_location.location smoke | stage_a | gates
"""
import importlib, json, math, os, sys, time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

LM = importlib.import_module("artifacts.experiments.20261123_located_memory.memory")
PR, S2, D = LM.PR, LM.S2, LM.D
HERE = Path(__file__).resolve().parent
RUN = HERE / "run"
DEV = torch.device(os.environ.get("LOC_DEVICE", "cuda" if torch.cuda.is_available() else "cpu"))
NCELL, PH, KM = 81, 32, 4                 # screen cells; phases (D = 64); motion mixture components (PLAN)
EXCL = 16                                 # recent frames excluded from recognition (PLAN)
KV, KL, KEYTOP = 16, 4, 64                # candidate views: by key, distinct places; nearest the estimate; key top first
EMB, BND = 32, 2.0                        # the verifier's cell code size; the bound on one cell's evidence (choices)
MINOV = 8                                 # cells a true alignment must share to be a verifier positive (choice)
WIDTH = 0.5                               # the read's similarity width, in motion units
VAR_MATCH = (WIDTH / 2) ** 2              # a verified match's variance (choice: half the width, squared)
ACC = 3                                   # frames a large correction must hold (ORB-SLAM3)
OUT_P, OUT_MIN, OUT_MAX, WIN = 0.5, 8, 48, 64
HOLD = 30                                 # TRAIN episodes 270-299 held out for the gates
SIGMA = 1.0                               # the code's similarity kernel width (choice, PLAN)
SENSED_VAR = 1e-6                         # a sensed step's variance (Classic's sensor is exact)
NFEAT = 13                                # the gate's evidence features (F_SENSED, F_CONS filled by the estimator)
F_SENSED, F_CONS = 10, 11
LANES = 32                                # episodes stepped together on the GPU in stage A
HIDE_MAX = 64                             # training queries hide the last EXCL-64 frames (return-like; this test only)
DIAG = ("proposed", "proposed16", "won", "proposed_rel", "won_rel", "ref_proposed16", "ref_won", "anchor_available", "right_anchor_available",
        "hypothesis_at_truth")
HYP, SUPPORTS = 4, 3                      # correction hypotheses per stream; current-side viewpoints before a commit is
                                          # considered (the user's design choice, 11-24; ORB-SLAM3 verifies in three)
NCF = 9                                   # the commit gate's evidence features
ADMIT, RISK = 0.5, 0.95                   # a match is evidence when more likely right than wrong; the map changes when
                                          # the commit gate gives at least 0.95 (the stated tolerance for wrong changes)
TAU_Q = 0.99                              # the motion-consistency tolerance: this quantile on calibration trajectories

# ---------------------------------------------------------------- data

def train_data():
    """located_memory's 300 TRAIN episodes with their S0 positions (the motion sensor)."""
    data = torch.load(LM.DATA / "tokens_train.pt")
    ck = torch.load(S2.P15, map_location="cpu", weights_only=False)
    split = D.load_split(ck["cfg"])
    rng = np.random.default_rng(20261123)                              # memory.tokens()'s draw, reproduced
    tr = [split["train"][i] for i in rng.choice(len(split["train"]), 300, replace=False)]
    spos, start = PR.label_positions(tr)
    for r, e, s0 in zip(data, tr, start):
        assert r["T"] == e.T
        r["pos"] = torch.as_tensor(spos[s0:s0 + e.T + 1])
    return data


def sensed(r):
    """The motion sensor: displacement since the previous frame [T + 1, 2] (zero at the start)."""
    pos = r["pos"].float()
    return torch.cat([torch.zeros(1, 2), pos[1:] - pos[:-1]])


# ---------------------------------------------------------------- calibration

class Calibration:
    """Each screen cell's offset and whether it shows the world, from the agent's own token correspondences under
    sensed motion (Pierce & Kuipers 1997). No renderer layout: reciprocal best matches between all 81 cells, then a
    robust L1 fit of o_k - o_k' = d over the largest connected component of links."""

    def __init__(self):
        self.S, self.N = {}, {}
        self.offset = torch.zeros(NCELL, 2)
        self.world = torch.zeros(NCELL, dtype=torch.bool)
        self.versions = []

    def observe(self, p0, p1, d):
        if float(d.abs().sum()) == 0:
            return
        key = (round(float(d[0]), 2), round(float(d[1]), 2))
        dm = torch.cdist(p0[None].float(), p1[None].float(), p=1)[0].double().cpu()
        self.S[key] = self.S.get(key, 0) + dm
        self.N[key] = self.N.get(key, 0) + 1

    def fit(self, min_n=50):
        links = []
        for key, Ssum in self.S.items():
            if self.N[key] < min_n:
                continue
            Dm = Ssum / self.N[key]
            fwd, bwd = Dm.argmin(1), Dm.argmin(0)
            links += [(k, int(fwd[k]), key) for k in range(NCELL) if int(bwd[fwd[k]]) == k and int(fwd[k]) != k]
        if not links:
            return
        par = list(range(NCELL))
        def find(a):
            while par[a] != a:
                par[a] = par[par[a]]; a = par[a]
            return a
        for k, kp, _ in links:
            par[find(k)] = find(kp)
        comp = defaultdict(list)
        for k in {k for k, _, _ in links} | {kp for _, kp, _ in links}:
            comp[find(k)].append(k)
        cells = sorted(max(comp.values(), key=len))
        ix = {k: i for i, k in enumerate(cells)}
        L = [(k, kp, d) for k, kp, d in links if k in ix and kp in ix]
        A = np.zeros((2 * len(L) + 2, 2 * len(cells))); y = np.zeros(2 * len(L) + 2)
        for i, (k, kp, d) in enumerate(L):
            for a in range(2):
                A[2 * i + a, 2 * ix[k] + a] = 1; A[2 * i + a, 2 * ix[kp] + a] = -1; y[2 * i + a] = d[a]
        A[-2, 0] = A[-1, 1] = 1                                          # gauge: the first cell at the origin
        w = np.ones(len(y))
        for _ in range(30):                                              # IRLS for the L1 fit
            sw = np.sqrt(w)[:, None]
            sol = np.linalg.lstsq(A * sw, y * sw[:, 0], rcond=None)[0]
            w = 1 / np.maximum(np.abs(A @ sol - y), 1e-3)
        sol = sol.reshape(-1, 2)
        res = np.abs(A @ sol.reshape(-1) - y)[:-2].reshape(-1, 2).max(1)
        good = {c for (k, kp, _), r_ in zip(L, res) if r_ <= 0.5 for c in (k, kp)}
        off = torch.zeros(NCELL, 2); world = torch.zeros(NCELL, dtype=torch.bool)
        sol = sol - np.median(sol, 0)
        for k in cells:
            if k in good:
                off[k] = torch.as_tensor(sol[ix[k]], dtype=torch.float32); world[k] = True
        self.offset, self.world = off, world
        self.versions.append({"transitions": int(sum(self.N.values())), "links": len(links),
                              "inconsistent_links": int((res > 0.5).sum()), "world_cells": int(world.sum())})

    def state(self):
        return {"offset": self.offset, "world": self.world, "versions": self.versions,
                "S": {str(k): v for k, v in self.S.items()}, "N": {str(k): v for k, v in self.N.items()}}

    def load(self, st):
        self.offset, self.world, self.versions = st["offset"].cpu(), st["world"].cpu(), st["versions"]
        self.S = {tuple(float(x) for x in k.strip("()").split(",")): v for k, v in st["S"].items()}
        self.N = {tuple(float(x) for x in k.strip("()").split(",")): v for k, v in st["N"].items()}

    def score(self):
        """Agreement with the renderer (scoring only): offsets up to a constant; world cells against the map cells
        without the player's."""
        truth = torch.stack([LM.KR[:LM.MAP].float(), LM.KC[:LM.MAP].float()], -1)
        mapc = torch.arange(LM.MAP) != LM.SELF
        w = self.world[:LM.MAP]
        common = w & mapc
        dif = (self.offset[:LM.MAP][common] - truth[common])
        const = dif.median(0).values
        return {"world_cells": int(self.world.sum()), "map_cells_world": int(common.sum()), "map_cells_expected": int(mapc.sum()),
                "nonmap_flagged_world": int(self.world[LM.MAP:].sum() + int(self.world[LM.SELF])),
                "offsets_exact_up_to_constant": float(((dif - const).abs() < 0.05).all(1).float().mean()) if common.any() else 0.0}


# ---------------------------------------------------------------- learned parts

class Motion(nn.Module):
    """p(δ | view, lighting, command): a mixture density network (Bishop 1994) taught by the motion sense."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(NCELL * 16 + 8 + 17, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, KM * 5))

    def forward(self, p, v, a):
        o = self.net(torch.cat([p.flatten(1).float(), v.float(), F.one_hot(a.clamp(min=0), 17).float()], -1)).view(-1, KM, 5)
        return o[..., 0].log_softmax(-1), o[..., 1:3], o[..., 3:5].clamp(-3, 3)    # σ ≥ 0.05: no degenerate spikes

    def nll(self, p, v, a, d):
        lp, mu, ls = self(p, v, a)
        lg = (-0.5 * ((d[:, None] - mu) / ls.exp()) ** 2 - ls - 0.5 * math.log(2 * math.pi)).sum(-1)
        return -torch.logsumexp(lp + lg, -1)

    def mode(self, p, v, a):
        """The mixture's highest-density point among its component means (one coherent motion; amended 11-24: the
        heaviest component's mean misses when the likely motion is split across components) and the mixture's total
        variance."""
        lp, mu, ls = self(p, v, a)
        w = lp.exp()
        m = (w[..., None] * mu).sum(1)
        var = ((w[..., None] * (ls.exp() ** 2 + mu ** 2)).sum(1) - m ** 2).sum(-1)
        dd = mu[:, :, None] - mu[:, None]
        dens = torch.logsumexp(lp[:, None] + (-0.5 * (dd / ls.exp()[:, None]) ** 2 - ls[:, None] - 0.5 * math.log(2 * math.pi)).sum(-1), -1)
        return mu[torch.arange(len(mu)), dens.argmax(-1)], var

    def sample(self, p, v, a, gen):
        lp, mu, ls = self(p, v, a)
        c = torch.multinomial(lp.exp(), 1, generator=gen)[:, 0]
        i = torch.arange(len(mu), device=mu.device)
        return mu[i, c] + ls[i, c].exp() * torch.randn(mu[i, c].shape, device=mu.device, generator=gen)


class Code(nn.Module):
    """The position code: phases Ω x over the path-integrated displacement x, commuting rotations with learned
    frequencies (Gao et al. 2019's block-diagonal form)."""

    def __init__(self, seed=20261124):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        per = torch.exp(torch.empty(PH).uniform_(math.log(2.0), math.log(64.0), generator=g))
        ang = torch.empty(PH).uniform_(0, 2 * math.pi, generator=g)
        self.W = nn.Parameter(torch.stack([torch.cos(ang), torch.sin(ang)], -1) * (2 * math.pi / per)[:, None])

    def phase(self, x):
        return x @ self.W.T

    def sim(self, a, b):
        return torch.cos(self.phase(a - b)).mean(-1)

    def rel(self, q, e):
        ph = self.phase(e - q)
        return torch.cat([ph.cos(), ph.sin()], -1)



class ViewKey(nn.Module):
    """The recognition key of a whole view: an orderless pool over its world cells (token with the lighting), so that
    overlapping views seen from different places can match. Where the view sits is the verifier's job."""

    def __init__(self):
        super().__init__()
        self.cell = nn.Sequential(nn.Linear(16 + 8, 128), nn.GELU(), nn.Linear(128, 128))
        self.out = nn.Sequential(nn.GELU(), nn.Linear(128, 128), nn.GELU(), nn.Linear(128, 32))

    def forward(self, tok, light, mask=None):
        """tok [N, n, 16], light [N, 8], mask [N, n] (the view's world cells) -> [N, 32] unit vectors."""
        h = self.cell(torch.cat([tok.float(), light.float()[:, None].expand(-1, tok.shape[1], -1)], -1))
        m = torch.ones(h.shape[:2], device=h.device) if mask is None else mask.float()
        return F.normalize(self.out((h * m[..., None]).sum(1) / m.sum(1, keepdim=True).clamp(min=1)), dim=-1)


class CellCode(nn.Module):
    """The verifier's per-cell code. Two sightings' evidence of showing the same place is BND·tanh(u·u'/BND + β):
    bounded both ways, so a moved mob, a changed cell or a lighting shift costs a little and never vetoes a match, and
    content common everywhere can learn to count for little. ν is the "none of these" logit."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(16 + 8, 128), nn.GELU(), nn.Linear(128, 128), nn.GELU(), nn.Linear(128, EMB))
        self.beta = nn.Parameter(torch.zeros(()))
        self.nu = nn.Parameter(torch.zeros(()))

    def forward(self, tok, light):
        """tok [..., n, 16], light [..., 8] -> [..., n, EMB]."""
        return self.net(torch.cat([tok.float(), light.float()[..., None, :].expand(*tok.shape[:-1], 8)], -1))

    def evidence(self, z):
        return BND * torch.tanh(z / BND + self.beta)


class CommitGate(nn.Module):
    """Whether a hypothesis's accumulated evidence should change the map: the probability that committing lands the
    target within the read's width, from its supports (count, mean and least match probability, viewpoint spread),
    its agreement with the motion history, the runner-up hypothesis, how the reference views earned their trust, and
    the lighting. One gate for both directions: inputs are the uncertain target's and the trusted reference's."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(NCF + 8, 32), nn.GELU(), nn.Linear(32, 1))

    def forward(self, f, v):
        return torch.sigmoid(self.net(torch.cat([f, v.float()], -1)))[..., 0]


class Gate(nn.Module):
    """Whether to accept the verified match, from the verifier's evidence and the lighting."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(NFEAT + 8, 64), nn.GELU(), nn.Linear(64, 1))

    def forward(self, f, v):
        return torch.sigmoid(self.net(torch.cat([f, v.float()], -1)))[..., 0]


# ---------------------------------------------------------------- alignment hypotheses

def pair_tables(calib):
    """The alignments the camera model allows. Cell c now and stored cell c' show the same place when the agent is at
    the stored frame's position plus off[c'] - off[c]; pairs are binned by that displacement at the read's width.
    Returns the world cells, each pair's bin [nW, nW], the bins' displacements [nD, 2], pairs per bin [nD] and a
    lookup from a displacement to its bin. Recomputed when the calibration changes."""
    sig = (len(calib.versions), float(calib.offset.sum()), int(calib.world.sum()))
    cached = getattr(calib, "_tables", None)
    if cached is not None and cached[0] == sig:
        return cached[1]
    cells = torch.nonzero(calib.world.cpu())[:, 0]
    o = calib.offset.detach().cpu()[cells].float()
    d = o[None, :] - o[:, None]                                          # [c, c', 2] = off[c'] - off[c]
    q = torch.round(d / WIDTH).long().view(-1, 2)
    uniq, inv = torch.unique(q, dim=0, return_inverse=True)
    dvec = torch.zeros(len(uniq), 2).index_reduce_(0, inv, d.reshape(-1, 2), "mean", include_self=False)
    lo = uniq.min(0).values
    span = uniq.max(0).values - lo + 1
    lut = torch.full((int(span[0]), int(span[1])), -1, dtype=torch.long)
    lut[uniq[:, 0] - lo[0], uniq[:, 1] - lo[1]] = torch.arange(len(uniq))
    tab = {"cells": cells.to(DEV), "DI": inv.view(len(cells), len(cells)).to(DEV), "dvec": dvec.to(DEV),
           "NP": torch.bincount(inv, minlength=len(uniq)).to(DEV), "lut": lut.to(DEV), "lo": lo.to(DEV),
           "offset": calib.offset.detach().cpu().float().to(DEV), "world": calib.world.cpu().to(DEV)}
    calib._tables = (sig, tab)
    return tab


def overlap(tab, dx):
    """World cells shared by two views whose positions differ by dx [..., 2] (the later minus the earlier)."""
    q = torch.round(dx / WIDTH).long() - tab["lo"]
    hi = torch.tensor(tab["lut"].shape, device=dx.device)
    ok = (q >= 0).all(-1) & (q < hi).all(-1)
    qc = torch.minimum(q.clamp(min=0), hi - 1)
    b = tab["lut"][qc[..., 0], qc[..., 1]]
    return torch.where(ok & (b >= 0), tab["NP"][b.clamp(min=0)], torch.zeros_like(b))


def candidates(sims, X, valid, x_est):
    """The shortlist, shared by training and the estimator: the top views by key similarity, kept distinct by place
    (a view is dropped when a better-ranked one was stored within the read's width), then the views stored nearest
    the estimate. sims [B, F], X [B, F, 2], valid [B, F], x_est [B, 2] -> frames [B, KV + KL] and their validity."""
    B, Fm = valid.shape
    dev = sims.device
    sims = (sims + 1e-6 * torch.arange(Fm, device=sims.device).float() / max(Fm, 1)).masked_fill(~valid, -float("inf"))
    k = min(KEYTOP, Fm)
    sv, si = sims.topk(k, dim=-1)
    ok = torch.isfinite(sv)
    Xi = torch.gather(X, 1, si[..., None].expand(-1, -1, 2))
    close = (Xi[:, :, None] - Xi[:, None]).abs().amax(-1) < WIDTH
    earlier = torch.ones(k, k, dtype=torch.bool, device=dev).tril(-1)
    first = ok & ~(close & earlier & ok[:, None, :]).any(-1)
    order = torch.argsort((~first).to(torch.int8), dim=-1, stable=True)[:, :KV]
    c1, v1 = torch.gather(si, 1, order), torch.gather(first, 1, order)
    if c1.shape[1] < KV:
        pad = KV - c1.shape[1]
        c1 = torch.cat([c1, torch.zeros(B, pad, dtype=torch.long, device=dev)], 1)
        v1 = torch.cat([v1, torch.zeros(B, pad, dtype=torch.bool, device=dev)], 1)
    dist = (X - x_est[:, None]).abs().amax(-1).masked_fill(~valid, float("inf"))
    kl = min(KL, Fm)
    dv, c2 = dist.topk(kl, dim=-1, largest=False)
    v2 = torch.isfinite(dv) & ~((c2[..., None] == c1[:, None]) & v1[:, None]).any(-1)
    if kl < KL:
        c2 = torch.cat([c2, torch.zeros(B, KL - kl, dtype=torch.long, device=dev)], 1)
        v2 = torch.cat([v2, torch.zeros(B, KL - kl, dtype=torch.bool, device=dev)], 1)
    return torch.cat([c1, c2], 1), torch.cat([v1, v2], 1)


def align(tab, z, wmc, Xc, cvalid):
    """Every alignment of the current view with each candidate: z [B, K, nW, nW] the evidence of each cell pair (now,
    stored), wmc [B, K, nW] the candidate's world cells, Xc [B, K, 2] its stored position. Returns the agent places each
    alignment implies [B, K, nD, 2], their scores (summed evidence) and overlaps (cells shared) [B, K, nD]."""
    B, K, nW, _ = z.shape
    nD = len(tab["NP"])
    w = wmc[:, :, None, :].expand(B, K, nW, nW).float()
    idx = tab["DI"].reshape(1, 1, -1).expand(B, K, -1)
    score = torch.zeros(B, K, nD, device=z.device).scatter_add_(2, idx, (z * w).reshape(B, K, -1))
    ovl = torch.zeros(B, K, nD, device=z.device).scatter_add_(2, idx, w.reshape(B, K, -1)) * cvalid[..., None]
    return Xc[:, :, None] + tab["dvec"][None, None], score, ovl


def decide(nu, xh, score, ovl, x_now, var_since, lost, cand_var=None, provisional=None):
    """The verifier's answer and the alignment gate's evidence. Returns has [B], the best alignment's place [B, 2], its
    candidate index [B] (within the flattened candidates), and the features [B, NFEAT]. With cand_var (the candidates'
    variance when written) and provisional, the uncertainty features are the uncertain target's, whichever end it is:
    the current pose when provisional, the matched stored view otherwise (Codex, 11-24)."""
    B = xh.shape[0]
    hv = (ovl > 0).flatten(1)
    lg = score.flatten(1).masked_fill(~hv, -float("inf"))
    xf = xh.flatten(1, 2)
    has = hv.any(-1)
    best = lg.argmax(-1)
    bb = torch.arange(B, device=xh.device)
    xb, sb = xf[bb, best], lg[bb, best]
    Z = torch.logsumexp(torch.cat([lg, nu.expand(B, 1)], -1), -1)
    gap = lambda x: (xf - x[:, None]).abs().amax(-1)
    same = (gap(xb) < WIDTH) & hv
    p_place = torch.exp(torch.logsumexp(lg.masked_fill(~same, -float("inf")), -1) - Z)
    p_none = torch.exp(nu - Z)
    far = (gap(xb) > 2 * WIDTH) & hv
    second = torch.where(far.any(-1), lg.masked_fill(~far, -float("inf")).amax(-1), torch.zeros_like(sb))
    near = (gap(x_now) < WIDTH) & hv
    s_null = torch.where(near.any(-1), lg.masked_fill(~near, -float("inf")).amax(-1), torch.zeros_like(sb))
    delta = xb - x_now
    tv = var_since if cand_var is None else torch.where(provisional, var_since, cand_var[bb, best // xh.shape[2]])
    sd = tv.clamp(min=1e-12).sqrt()
    lost = lost if provisional is None else lost & provisional
    f = torch.stack([p_place, p_none, sb / 10, second / 10, s_null / 10, near.any(-1).float(), ovl.flatten(1)[bb, best] / 62,
                     delta.norm(dim=-1) / 4, (delta.norm(dim=-1) / sd.clamp(min=1e-3)).clamp(max=100) / 10, sd.clamp(max=20),
                     torch.zeros_like(sb), torch.zeros_like(sb), lost.float()], -1)
    f = torch.nan_to_num(f, nan=0.0, posinf=10.0, neginf=-10.0) * has[:, None]
    return has, xb, best, f


def outage_mask(T, rng):
    """The training schedule: in each 64-step window, with probability 0.5, the sense is withheld for 8-48 steps."""
    m = np.zeros(T + 1, bool)
    for w0 in range(1, T + 1, WIN):
        if rng.random() < OUT_P:
            L = int(rng.integers(OUT_MIN, OUT_MAX + 1)); s = w0 + int(rng.integers(0, max(1, WIN - L)))
            m[s:min(T + 1, s + L)] = True
    return m


# ---------------------------------------------------------------- stage A: the outage schedule, and the parts reused unchanged

def train_motion(data, passes=8):
    """The motion model by maximum likelihood on the sense. Fixed 11-24 after the sixth stage A: the first stage A's
    model had collapsed to "stay" for every command (exact discrete displacements drove its components into
    degenerate spikes, with no spread floor and no clipping). Each component's spread now has a floor, gradients are
    clipped, and training runs 8 passes."""
    mot = Motion().to(DEV)
    opt = torch.optim.Adam(mot.parameters(), lr=1e-3)
    X = [(r["p"][:-1].float(), r["v"][:-1].float(), r["prev_action"][1:], sensed(r)[1:]) for r in data]
    P, V, A, Dd = (torch.cat([x[i] for x in X]) for i in range(4))
    g = torch.Generator().manual_seed(0)
    for ps in range(passes):
        perm = torch.randperm(len(P), generator=g); tot = 0.0
        for i in range(0, len(P), 512):
            b = perm[i:i + 512]
            loss = mot.nll(P[b].to(DEV), V[b].to(DEV), A[b].to(DEV), Dd[b].to(DEV)).mean()
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(mot.parameters(), 1.0); opt.step(); tot += float(loss) * len(b)
        print(f"motion pass {ps} nll {tot / len(P):.4f}", flush=True)
    return mot


def motion_restarts(fit, val, seeds=(0, 1, 2), passes=8):
    """The motion model from several predeclared restarts, the one with the lowest likelihood loss on validation
    episodes it never trained on (Codex)."""
    best, rep = None, []
    for sd in seeds:
        torch.manual_seed(sd)
        mot = train_motion(fit, passes=passes).eval().requires_grad_(False)
        chk = motion_check(mot, val)
        rep.append(dict(chk, seed=sd))
        if best is None or chk["validation_nll"] < best[0]:
            best = (chk["validation_nll"], mot, sd)
    return best[1], {"restarts": rep, "chosen_seed": best[2]}


def motion_check(mot, data, H=16):
    """On held-out episodes: the validation loss; how often the selected motion is the sensed one (movement commands
    and the rest); the probability mass within half a cell of the realised displacement, and (movement commands, a
    Classic diagnostic) outside both feasible outcomes, staying and moving as commanded; and the error of 16-step
    displacements sampled from the mixture with the real views as inputs (Codex)."""
    P = torch.cat([r["p"][:-1].float() for r in data]); V = torch.cat([r["v"][:-1].float() for r in data])
    A = torch.cat([r["prev_action"][1:] for r in data]); D = torch.cat([sensed(r)[1:] for r in data])
    with torch.no_grad():
        mode = torch.cat([mot.mode(P[i:i + 4096].to(DEV), V[i:i + 4096].to(DEV), A[i:i + 4096].to(DEV))[0].cpu() for i in range(0, len(P), 4096)])
    right = (mode - D).abs().amax(-1) < 0.5
    move = (A >= 1) & (A <= 4)
    with torch.no_grad():
        outs = [mot(P[i:i + 4096].to(DEV), V[i:i + 4096].to(DEV), A[i:i + 4096].to(DEV)) for i in range(0, len(P), 4096)]
        nll = torch.cat([mot.nll(P[i:i + 4096].to(DEV), V[i:i + 4096].to(DEV), A[i:i + 4096].to(DEV), D[i:i + 4096].to(DEV)).cpu() for i in range(0, len(P), 4096)])
    lp, mu, ls = (torch.cat([o[k] for o in outs]).cpu() for k in range(3))
    sd = ls.exp()
    Phi = lambda x: 0.5 * (1 + torch.erf(x / math.sqrt(2)))
    box = lambda c: (lp.exp() * (Phi((c[:, None] + 0.5 - mu) / sd) - Phi((c[:, None] - 0.5 - mu) / sd)).prod(-1)).sum(-1)
    cmd = torch.zeros_like(D)
    for a, v in ((1, (0., -1.)), (2, (0., 1.)), (3, (-1., 0.)), (4, (1., 0.))):
        cmd[A == a] = torch.tensor(v)
    feasible = box(torch.zeros_like(D)) + box(cmd)
    g = torch.Generator().manual_seed(11)
    errs, k0 = [], 0
    for r in data:
        n = r["T"]
        with torch.no_grad():
            smp = mot.sample(P[k0:k0 + n].to(DEV), V[k0:k0 + n].to(DEV), A[k0:k0 + n].to(DEV), torch.Generator(device=DEV).manual_seed(11 + k0)).cpu()
        for w0 in range(0, n - H + 1, H):
            errs.append(float((smp[w0:w0 + H].sum(0) - D[k0 + w0:k0 + w0 + H].sum(0)).abs().max()))
        k0 += n
    res = {"validation_nll": float(nll.mean()), "movement_commands": int(move.sum()), "movement_right": float(right[move].float().mean()),
           "movement_moved": float((D[move].abs().sum(-1) > 0).float().mean()), "other_right": float(right[~move].float().mean()),
           "mass_within_half_cell_of_realised": float(box(D).mean()), "movement_mass_outside_feasible": float((1 - feasible[move]).mean()),
           "sampled_16_step_error_median": float(np.median(errs)) if errs else None}
    print("motion check", json.dumps(res), flush=True)
    return res


def train_code(data, steps=2000):
    code = Code().to(DEV)
    opt = torch.optim.Adam(code.parameters(), lr=1e-2)
    xs = [torch.cumsum(sensed(r), 0) for r in data]
    g = torch.Generator().manual_seed(1)
    for s in range(steps):
        e = [xs[int(i)] for i in torch.randint(len(xs), (64,), generator=g)]
        a = torch.stack([x[int(torch.randint(len(x), (1,), generator=g))] for x in e])
        b = torch.stack([x[int(torch.randint(len(x), (1,), generator=g))] for x in e])
        near = a + torch.randint(-3, 4, (64, 2), generator=g).float()
        A_, B_ = torch.cat([a, a]).to(DEV), torch.cat([b, near]).to(DEV)
        target = torch.exp(-((A_ - B_) ** 2).sum(-1) / (2 * SIGMA ** 2))
        loss = ((code.sim(A_, B_) - target) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        if s % 500 == 0:
            print(f"code step {s} loss {float(loss):.5f}", flush=True)
    return code

# ---------------------------------------------------------------- stage A: the recognition parts

def episode_views(data, tab):
    """Per episode on the GPU: positions from the sensed motion [T + 1, 2], world-cell tokens [T + 1, nW, 16] (half),
    lighting [T + 1, 8], T."""
    cells = tab["cells"].cpu()
    return [(torch.cumsum(sensed(r), 0).to(DEV), r["p"][:, cells].to(DEV), r["v"].to(DEV).float(), r["T"]) for r in data]


def train_view_key(data, calib, steps=3000, nq=128, nneg=63, tau=0.1):
    """InfoNCE over views (temperature 0.1): a frame's view against an older view sharing at least 16 world cells (by
    the agent's own sensed motion, any age or light), and 63 older views sharing none, half of them the closest by mean
    raw token (lookalikes). Only views before a hidden recent stretch of EXCL-64 frames, as a return after an outage
    faces them (this test's stand-in: in P1 the key learns from the estimator's own candidate sets)."""
    tab = pair_tables(calib)
    eps = [e for e in episode_views(data, tab) if e[3] > EXCL + 2]
    means = [tok.float().mean(1) for _, tok, _, _ in eps]
    key = ViewKey().to(DEV)
    opt = torch.optim.Adam(key.parameters(), lr=1e-3)
    g = np.random.default_rng(2)
    for s_ in range(steps):
        qs, ps, ns = [], [], []
        while len(qs) < nq:
            i = int(g.integers(len(eps)))
            X, tok, v, T = eps[i]
            t = int(g.integers(EXCL + 2, T + 1))
            w = min(int(g.integers(EXCL, HIDE_MAX + 1)), t - 2)             # a hidden recent stretch, as a return faces
            ov = overlap(tab, X[t] - X[:t - w])
            pos, neg = torch.nonzero(ov >= 16)[:, 0], torch.nonzero(ov == 0)[:, 0]
            if not len(pos) or len(neg) < nneg:
                continue
            dd = (means[i][neg] - means[i][t]).abs().mean(-1)
            hard = neg[dd.topk(nneg // 2, largest=False).indices]
            rnd = neg[torch.as_tensor(g.integers(len(neg), size=nneg - nneg // 2), device=DEV)]
            qs.append((i, t)); ps.append((i, int(pos[int(g.integers(len(pos)))]))); ns.append((i, torch.cat([hard, rnd])))
        enc = lambda items: key(torch.stack([eps[i][1][f] for i, f in items]).reshape(-1, len(tab["cells"]), 16),
                                torch.stack([eps[i][2][f] for i, f in items]).reshape(-1, 8))
        kq, kp, kn = enc(qs), enc(ps), enc(ns).view(nq, nneg, 32)
        logits = torch.cat([(kq * kp).sum(-1, keepdim=True), torch.einsum("qd,qnd->qn", kq, kn)], -1) / tau
        loss = F.cross_entropy(logits, torch.zeros(nq, dtype=torch.long, device=DEV))
        opt.zero_grad(); loss.backward(); opt.step()
        if s_ % 250 == 0 or s_ == steps - 1:
            print(f"view key step {s_} loss {float(loss):.4f} top1 {float((logits.argmax(-1) == 0).float().mean()):.3f}", flush=True)
    return key


def train_verifier(data, calib, key, steps=3000, nq=64, drop=0.25, displace=12.0):
    """Cross-entropy over alignments with a "none of these" answer (Bârsan et al. 2018's loss over pose hypotheses).
    For a frame: the candidates the estimator would check (the trained key's shortlist, distinct places, plus the views
    nearest an estimate displaced by up to 12 cells), and every alignment of each with the frame. Positives: the
    alignments at the true place (by sensed motion) sharing at least MINOV cells. Candidates come from before a hidden
    recent stretch of EXCL-64 frames, as a return faces them (this test's stand-in for the estimator's own candidate
    sets, which P1 will use). With probability 0.25 every candidate
    showing the true place is removed and the answer is none; frames with no candidate showing it answer none; frames
    whose only true alignments share fewer than MINOV cells are skipped."""
    tab = pair_tables(calib)
    nW = len(tab["cells"])
    eps = [e for e in episode_views(data, tab) if e[3] > EXCL + 2]
    with torch.no_grad():
        keys = [torch.cat([key(tok[a:a + 1024], v[a:a + 1024]) for a in range(0, T + 1, 1024)]) for X, tok, v, T in eps]
    cc = CellCode().to(DEV)
    opt = torch.optim.Adam(cc.parameters(), lr=1e-3)
    g = np.random.default_rng(3)
    gt = torch.Generator(device=DEV).manual_seed(3)
    for s_ in range(steps):
        qi = [int(i) for i in g.integers(len(eps), size=nq)]
        qt = [int(g.integers(EXCL + 2, eps[i][3] + 1)) for i in qi]
        nv = [t - min(int(g.integers(EXCL, HIDE_MAX + 1)), t - 2) for t in qt]   # views before a hidden recent stretch
        Fm = max(nv)
        Kb = torch.zeros(nq, Fm, 32, device=DEV); Xb = torch.zeros(nq, Fm, 2, device=DEV)
        Vb = torch.zeros(nq, Fm, dtype=torch.bool, device=DEV)
        for b, (i, n) in enumerate(zip(qi, nv)):
            Kb[b, :n] = keys[i][:n]; Xb[b, :n] = eps[i][0][:n]; Vb[b, :n] = True
        xq = torch.stack([eps[i][0][t] for i, t in zip(qi, qt)])
        kq = torch.stack([keys[i][t] for i, t in zip(qi, qt)])
        x_est = xq + (torch.rand(nq, 2, device=DEV, generator=gt) * 2 - 1) * displace
        cand, cv = candidates(torch.einsum("bd,bfd->bf", kq, Kb), Xb, Vb, x_est)
        Xc = torch.gather(Xb, 1, cand[..., None].expand(-1, -1, 2))
        shows = overlap(tab, xq[:, None] - Xc) > 0
        cv = cv & ~(shows & (torch.rand(nq, device=DEV, generator=gt) < drop)[:, None])
        tq = torch.stack([eps[i][1][t] for i, t in zip(qi, qt)]); vq = torch.stack([eps[i][2][t] for i, t in zip(qi, qt)])
        tc = torch.stack([eps[i][1][cand[b]] for b, i in enumerate(qi)]); vc = torch.stack([eps[i][2][cand[b]] for b, i in enumerate(qi)])
        z = cc.evidence(torch.einsum("bce,bkde->bkcd", cc(tq, vq), cc(tc, vc)))
        xh, score, ovl = align(tab, z, torch.ones(*cand.shape, nW, dtype=torch.bool, device=DEV), Xc, cv)
        at = (xh - xq[:, None, None]).abs().amax(-1) < WIDTH
        pos, weak = (at & (ovl >= MINOV)).flatten(1), (at & (ovl > 0)).flatten(1)
        lg = score.flatten(1).masked_fill((ovl == 0).flatten(1), -float("inf"))
        Z = torch.logsumexp(torch.cat([lg, cc.nu.expand(nq, 1)], -1), -1)
        tgt = torch.where(pos.any(-1), torch.logsumexp(lg.masked_fill(~pos, -float("inf")), -1), cc.nu.expand(nq))
        use = pos.any(-1) | ~weak.any(-1)
        loss = ((Z - tgt) * use).sum() / use.sum().clamp(min=1)
        opt.zero_grad(); loss.backward(); opt.step()
        if s_ % 250 == 0 or s_ == steps - 1:
            with torch.no_grad():
                am = torch.cat([lg, cc.nu.expand(nq, 1)], -1).argmax(-1)
                none = am == lg.shape[1]
                right = torch.where(none, ~pos.any(-1), torch.gather(pos, 1, am.clamp(max=lg.shape[1] - 1)[:, None])[:, 0])
            print(f"verifier step {s_} loss {float(loss):.4f} right {float(right[use].float().mean()):.3f} "
                  f"none_share {float((~pos.any(-1))[use].float().mean()):.3f} used {int(use.sum())}", flush=True)
    return cc


def run_group(parts, eps, mode="full", masks=None, gate=True, diag=False):
    """Episodes as lanes of batch.BatchMemory on the GPU, LANES at a time, grouped by length. Returns per episode: x
    before and after each step, the final codes, the true integrated displacement (scoring), the proposals' log, and
    with diag, per frame: whether an alignment at the true place was scored (with any, or at least 16, shared cells)
    and whether it won, for the learned recognition and the frozen-token reference."""
    BT = importlib.import_module("artifacts.experiments.20261124_learned_location.batch")
    tab = pair_tables(parts["calib"])
    order = sorted(range(len(eps)), key=lambda i: eps[i]["T"])
    out = [None] * len(eps)
    for g0 in range(0, len(order), LANES):
        idx = order[g0:g0 + LANES]
        grp = [eps[i] for i in idx]
        B, C = len(grp), max(e["T"] for e in grp) + 1
        XT = torch.zeros(B, C, 2, device=DEV)
        for b, e in enumerate(grp):
            XT[b, :e["T"] + 1] = torch.cumsum(sensed(e), 0).to(DEV)
        xpost = torch.zeros(B, C, 2, device=DEV)
        names = DIAG
        rec = {k: torch.zeros(B, C, dtype=torch.bool, device=DEV) for k in names}
        bi = torch.arange(B, device=DEV)

        def post(mem, tt, active):
            t = int(tt[0])
            xpost[:, t] = mem.X[bi, tt]
            if diag and mem.last is not None:
                xt = XT[:, t]
                for k, L in (("", mem.last["learned"]), ("ref_", mem.last["ref"])):
                    xf, ov, xb, has = L[:4]
                    at = (xf - xt[:, None]).abs().amax(-1) < WIDTH
                    if not k:
                        rec["proposed"][:, t] = (at & (ov > 0)).any(-1) & active
                    rec[k + "proposed16"][:, t] = (at & (ov >= 16)).any(-1) & active
                    rec[k + "won"][:, t] = has & ((xb - xt).abs().amax(-1) < WIDTH) & active
                    if not k:                                            # relative: the alignment equals the true displacement
                        fr = L[5]
                        rel = ((xf - L[7]) - (xt[:, None] - XT[bi[:, None], fr])).abs().amax(-1) < WIDTH
                        rec["proposed_rel"][:, t] = (rel & (ov > 0)).any(-1) & active
                        best = L[4].masked_fill(ov == 0, -float("inf")).argmax(-1)
                        rec["won_rel"][:, t] = has & rel[bi, best] & active
                Fm = t - EXCL                                            # a trustworthy anchor exists: an anchored view sharing at
                if Fm > 0:                                               # least 16 cells with the view (true positions), stored right
                    an = mem.anch[:, :Fm] & (overlap(tab, XT[:, t, None] - XT[:, :Fm]) >= 16)
                    right = (mem.X[:, :Fm] - XT[:, :Fm]).abs().amax(-1) < WIDTH
                    rec["anchor_available"][:, t] = an.any(-1) & active
                    rec["right_anchor_available"][:, t] = (an & right).any(-1) & active
                at = ((mem.hd - (XT[:, t] - mem.path)[:, None]).abs().amax(-1) < WIDTH) & (mem.hn > 0)
                rec["hypothesis_at_truth"][:, t] = at.any(-1) & active
        mem, xpre = BT.run_lanes(parts, grp, mode, [masks[i] for i in idx] if masks is not None else None,
                                 keep_log=True, post_hook=post, gate=gate, ref=diag)
        for b, i in enumerate(idx):
            n = grp[b]["T"] + 1
            out[i] = {"vo": (int(mem._vo_used), int(mem._vo_asked)) if b == 0 else (0, 0), "xpre": xpre[b, :n].cpu(), "xpost": xpost[b, :n].cpu(), "X": mem.X[b, :n].cpu(), "xtrue": XT[b, :n].cpu(),
                      "var": mem.var[b, :n].cpu(), "log": mem.log[b], "commits": mem.commits[b], "cands": mem.cands[b],
                      **{k: v[b, :n].cpu() for k, v in rec.items()}}
        del mem
        torch.cuda.empty_cache()
    return out


def calibrate_tau(parts, data, rng):
    """The motion-consistency tolerance, fitted on calibration trajectories (Codex): with the training outages and no
    recognition, the quantile TAU_Q of the motion-only error over its accumulated standard deviation,
    |x_true - x|∞ / sqrt(V + σ²_match), at provisional frames."""
    masks = [outage_mask(r["T"], rng) for r in data]
    ratios = []
    for o in run_group(parts, data, "none", masks):
        V = torch.cumsum(o["var"], 0)
        sel = V > VAR_MATCH
        ratios.append(((o["xtrue"] - o["X"]).abs().amax(-1) / (V + VAR_MATCH).sqrt())[sel])
    r = torch.cat(ratios)
    tau = float(torch.quantile(r, TAU_Q)) if len(r) else 3.0
    print("tau", json.dumps({"tau": tau, "frames": len(r), "median_ratio": float(r.median()) if len(r) else None}), flush=True)
    return tau


def collect(parts, data, rng, gate, returns=False):
    """Proposals and commit candidates over episodes with training outages, scored in hindsight against the withheld
    sense. Proposals: the gate's evidence, the lighting, whether the best alignment is right (relative: it equals the
    true displacement between the two views), whether it is large. Commit candidates: the commit gate's evidence, the
    lighting, whether committing lands the target within the read's width (absolute: what a map change must get right)."""
    masks = [outage_mask(r["T"], rng) for r in data]
    if returns:                                                          # plus return-like outages (a test stand-in)
        for m, r in zip(masks, data):
            for a, L, s_ in return_events(r)[0]:
                m[a:a + L] = True
    rows, cands = [], []
    for r, o in zip(data, run_group(parts, data, "full", masks, gate=gate)):
        xt = o["xtrue"]
        for t, f, dl, _, _, _, bf, bd in o["log"]:
            rows.append((f, r["v"][t].float(), float((bd - (xt[t] - xt[bf])).abs().max()) < WIDTH, float(dl.abs().max()) > WIDTH))
        for kind, t, tg, fe, lv, pose, _ in o["cands"]:
            cands.append((fe, lv, float((pose - xt[tg]).abs().max()) < WIDTH, kind))
    return rows, cands


PLATT_MIN = 200                           # outcomes a calibration needs before it is trusted (choice, 11-24)


def platt(p, y, steps=300):
    """Platt scaling (a, b): sigmoid(a logit(p) + b) fitted to the outcomes y on calibration episodes, so that a gate's
    output means what it says. Platt's own target smoothing regularises it: the positive targets are (N+ + 1)/(N+ + 2)
    and the negative 1/(N- + 2). With fewer than PLATT_MIN outcomes, the calibration is not trusted and returns None:
    the caller reports it, and no map change is allowed on an uncalibrated gate."""
    if len(y) < PLATT_MIN:
        return None
    npos, nneg = float(y.sum()), float((1 - y).sum())
    y = torch.where(y > 0.5, torch.full_like(y, (npos + 1) / (npos + 2)), torch.full_like(y, 1 / (nneg + 2)))
    z = torch.logit(p.clamp(1e-6, 1 - 1e-6)).detach()
    ab = torch.tensor([1.0, 0.0], device=z.device, requires_grad=True)
    opt = torch.optim.Adam([ab], lr=0.05)
    for _ in range(steps):
        loss = F.binary_cross_entropy_with_logits(ab[0] * z + ab[1], y)
        opt.zero_grad(); loss.backward(); opt.step()
    return (float(ab[0]), float(ab[1]))


def train_commit_gate(cands, steps=800):
    """The commit gate learns, in hindsight, whether committing lands the target (binary cross-entropy)."""
    Fm = torch.stack([c[0] for c in cands]).to(DEV); V = torch.stack([c[1] for c in cands]).to(DEV)
    y = torch.tensor([c[2] for c in cands], dtype=torch.float32, device=DEV)
    gate = CommitGate().to(DEV)
    opt = torch.optim.Adam(gate.parameters(), lr=3e-3)
    for _ in range(steps):
        loss = F.binary_cross_entropy(gate(Fm, V).clamp(1e-6, 1 - 1e-6), y)
        opt.zero_grad(); loss.backward(); opt.step()
    return gate


def calibrate(gate, rows, label=2, light=1):
    """A gate's Platt parameters on calibration rows, and what its calibrated output does there."""
    if not rows:
        return (1.0, 0.0), {"rows": 0}
    Fm = torch.stack([x[0] for x in rows]).to(DEV); V = torch.stack([x[light] for x in rows]).to(DEV)
    y = torch.tensor([x[label] for x in rows], dtype=torch.float32, device=DEV)
    with torch.no_grad():
        p = gate(Fm, V)
    ab = platt(p, y)
    st = {"rows": len(rows), "right_share": float(y.mean()), "calibrated": ab is not None}
    if ab is None:
        return None, st
    pc = torch.sigmoid(ab[0] * torch.logit(p.clamp(1e-6, 1 - 1e-6)) + ab[1])
    st["max_reachable"] = float(torch.sigmoid(torch.tensor(ab[0] * 13.8155 + ab[1])))
    for th in (ADMIT, RISK):
        sel = pc >= th
        st[f"at_{th}"] = {"accepted": int(sel.sum()), "right": float(y[sel].mean()) if sel.any() else None}
    return ab, st


def train_gate(rows, steps=1500):
    """The gate learns whether the verified alignment is right (binary cross-entropy on the relative label)."""
    Fm = torch.stack([x[0] for x in rows]).to(DEV); V = torch.stack([x[1] for x in rows]).to(DEV)
    y = torch.tensor([x[2] for x in rows], dtype=torch.float32, device=DEV)
    gate = Gate().to(DEV)
    opt = torch.optim.Adam(gate.parameters(), lr=1e-3)
    g = torch.Generator().manual_seed(3)
    for s in range(steps):
        b = torch.randint(len(Fm), (1024,), generator=g).to(DEV)
        loss = F.binary_cross_entropy(gate(Fm[b], V[b]).clamp(1e-6, 1 - 1e-6), y[b])
        opt.zero_grad(); loss.backward(); opt.step()
    return gate


def save(parts, path=None):
    RUN.mkdir(parents=True, exist_ok=True)
    torch.save({k: parts[k].state_dict() for k in ("motion", "code", "key", "cell", "gate")} |
               {"commit": parts["commit"].state_dict() if parts.get("commit") is not None else None,
                "platt": parts.get("platt"), "commit_platt": parts.get("commit_platt"),
                "theta": parts["theta"], "tau": parts.get("tau"), "vo": parts.get("vo", False), "calib": parts["calib"].state(), "stats": parts.get("stats")}, path or RUN / "location_v2.pt")


def load(path=None):
    st = torch.load(path or os.environ.get("LOC_PARTS") or RUN / "location_v2.pt", map_location=DEV, weights_only=False)
    parts = {"motion": Motion().to(DEV), "code": Code().to(DEV), "key": ViewKey().to(DEV), "cell": CellCode().to(DEV),
             "gate": Gate().to(DEV), "calib": Calibration()}
    for k in ("motion", "code", "key", "cell", "gate"):
        parts[k].load_state_dict(st[k]); parts[k].eval().requires_grad_(False)
    parts["calib"].load(st["calib"])
    parts["theta"], parts["stats"], parts["tau"] = st["theta"], st.get("stats"), st.get("tau")
    parts["platt"], parts["commit_platt"], parts["commit"] = st.get("platt"), st.get("commit_platt"), None
    parts["vo"] = st.get("vo", False)
    if st.get("commit") is not None:
        parts["commit"] = CommitGate().to(DEV); parts["commit"].load_state_dict(st["commit"]); parts["commit"].eval().requires_grad_(False)
    return parts


def stage_a_commit(src, motion=False, smoke=False):
    """The commit gate alone, on a frozen checkpoint (amended 11-24 after the seventh stage A; Codex): the tracker, the
    verifier and the alignment gate stay as they are. The commit gate is trained on candidates collected with tracking
    under the training outage schedule plus return-like outages (a declared test stand-in: tracking leaves the training
    schedule too few drifted moments), on separate fit (TRAIN 0-119) and calibration (TRAIN 200-269) episodes, in two
    rounds: every candidate commits, then the gate is active. With motion, the motion model is refitted first from three
    restarts on TRAIN 0-169, chosen on 170-199, and τ is recalibrated."""
    t0 = time.time()
    data = train_data()
    parts = load(RUN / src)
    stats = {"source": src, "motion_refit": motion}
    if motion:
        parts["motion"], stats["motion"] = motion_restarts(data[:8] if smoke else data[:170], data[8:12] if smoke else data[170:200],
                                                           seeds=(0,) if smoke else (0, 1, 2), passes=1 if smoke else 8)
        parts["tau"] = calibrate_tau(parts, data[200:204] if smoke else data[200:270], np.random.default_rng(20261126))
    fit_eps, cal_eps = (data[:4], data[200:204]) if smoke else (data[:120], data[200:270])
    parts["commit"], parts["commit_platt"] = None, None
    rng = np.random.default_rng(20261128)
    rounds = []
    for rnd in (1, 2):
        _, cands = collect(parts, fit_eps, rng, gate=True, returns=True)
        _, cal_c = collect(parts, cal_eps, rng, gate=True, returns=True)
        st = {"round": rnd, "fit_candidates": len(cands), "calibration_candidates": len(cal_c),
              "fit_by_direction": {k: sum(c[3] == k for c in cands) for k in ("forward", "reverse")},
              "fit_would_land": float(np.mean([c[2] for c in cands])) if cands else None}
        if len(cands) >= 20 and len({c[2] for c in cands}) == 2:
            cg = train_commit_gate(cands, steps=50 if smoke else 800).eval().requires_grad_(False)
            parts["commit"] = cg
            parts["commit_platt"], st["commit_gate"] = calibrate(cg, cal_c)
        else:
            st["commit_gate"] = "too few candidates or one class"
        print("commit round", json.dumps(st, default=float), flush=True)
        rounds.append(st)
    parts["stats"] = dict(stats, commit_rounds=rounds, seconds=time.time() - t0, previous=parts.get("stats"))
    save(parts)
    print("stage A (commit gate) saved", flush=True)


def stage_a(n_train=200, smoke=False):
    """Stage A (amended 11-24 after the sixth): the camera calibration and the position code are the first stage A's
    (unchanged); the motion model is retrained (fixed); the key, the verifier and the motion model train on TRAIN 0-199;
    the gates fit on 0-119; τ and both gates' calibration use TRAIN 200-269, which no training touches; 270-299 stay
    held out for the gates."""
    t0 = time.time()
    data = train_data()
    tr = data[:8] if smoke else data[:n_train]
    cal_eps = data[200:204] if smoke else data[200:270]
    first = torch.load(RUN / "location.pt", map_location=DEV, weights_only=False)
    parts = {"calib": Calibration(), "code": Code().to(DEV), "vo": True}
    parts["calib"].load(first["calib"])
    parts["code"].load_state_dict(first["code"]); parts["code"].eval().requires_grad_(False)
    parts["motion"] = train_motion(tr, passes=1 if smoke else 8).eval().requires_grad_(False)
    motion_stats = motion_check(parts["motion"], cal_eps)
    parts["key"] = train_view_key(tr, parts["calib"], steps=20 if smoke else 3000, nq=16 if smoke else 128).eval().requires_grad_(False)
    parts["cell"] = train_verifier(tr, parts["calib"], parts["key"], steps=20 if smoke else 3000, nq=16 if smoke else 64).eval().requires_grad_(False)
    parts["gate"], parts["theta"] = Gate().to(DEV).eval(), None
    parts["platt"], parts["commit"], parts["commit_platt"] = None, None, None
    rng = np.random.default_rng(20261124)
    fit_eps = tr[:4] if smoke else tr[:120]
    parts["tau"] = calibrate_tau(parts, cal_eps, np.random.default_rng(20261126))
    rounds = []
    for rnd in (1, 2, 3):
        # 1: no admissions; the alignment gate learns. 2: the gate admits, every candidate commits; the gate retrains and
        # the commit gate learns. 3: both gates active; the commit gate retrains. Each gate is Platt-calibrated on the
        # calibration episodes under its round's conditions.
        rows, cands = collect(parts, fit_eps, rng, gate=(rnd >= 2))
        cal, cal_c = collect(parts, cal_eps, rng, gate=(rnd >= 2))
        print(f"round {rnd}: {len(rows)} proposals and {len(cands)} commit candidates to fit; {len(cal)} and {len(cal_c)} to calibrate", flush=True)
        st = {"round": rnd, "fit_rows": len(rows), "fit_candidates": len(cands)}
        if rnd <= 2:
            gate = train_gate(rows, steps=50 if smoke else 1500).eval().requires_grad_(False)
            parts["gate"] = gate
        parts["platt"], st["alignment_gate"] = calibrate(parts["gate"], cal)
        if rnd >= 2 and len(cands) >= 20 and len({c[2] for c in cands}) == 2:
            cg = train_commit_gate(cands, steps=50 if smoke else 800).eval().requires_grad_(False)
            parts["commit"] = cg
            parts["commit_platt"], st["commit_gate"] = calibrate(cg, cal_c)
        elif rnd >= 2:
            st["commit_gate"] = "too few candidates or one class: every candidate commits"
        print("round", json.dumps(st, default=float), flush=True)
        rounds.append(st)
    parts["stats"] = {"gate_rounds": rounds, "motion_check_on_calibration": motion_stats, "seconds": time.time() - t0}
    save(parts)
    print("stage A saved", json.dumps(parts["stats"]), flush=True)


# ---------------------------------------------------------------- stage A's gates

def smoke_code(code):
    """Closed paths return, orders agree, offsets compose, retrieval is unchanged by the origin (PLAN gate 1)."""
    g = torch.Generator().manual_seed(5)
    steps = torch.tensor([[1., 0], [0, 1], [-1, 0], [0, -1]], device=DEV)
    x0 = torch.randn(2, generator=g).to(DEV) * 10
    loop = code.phase(x0 + steps.sum(0)) - code.phase(x0)
    ab = code.phase(x0 + steps[0] + steps[1]); ba = code.phase(x0 + steps[1] + steps[0])
    o = torch.tensor([2., -3], device=DEV); d = torch.tensor([1., 1], device=DEV)
    comp = code.phase(x0 + d + o) - (code.phase(x0) + code.phase(d) + code.phase(o))
    c = torch.randn(2, generator=g).to(DEV) * 17
    sim0, sim1 = code.sim(x0, x0 + o), code.sim(x0 + c, x0 + o + c)
    wrap = lambda z: torch.remainder(z + math.pi, 2 * math.pi) - math.pi
    res = {"closed_loop_max": float(wrap(loop).abs().max()), "order_max": float(wrap(ab - ba).abs().max()),
           "offset_composition_max": float(wrap(comp).abs().max()), "origin_change": float((sim0 - sim1).abs())}
    res["pass"] = all(v < 1e-4 for v in res.values())
    return res


def revisit_coverage(parts, r, o):
    """With the sense: on revisit lookups (reading 2's definition), whether the right world cell is among the read's 5
    best distinct places by code similarity to the query's place (PLAN's diversified shortlist). Places are binned at
    the read's width; the true place is scored through the true positions."""
    pos, T = r["pos"], r["T"]
    code, calib = parts["code"], parts["calib"]
    world, off = calib.world.to(DEV), calib.offset.to(DEV)
    wc = torch.nonzero(world)[:, 0]
    X, xpre, xtrue = o["X"].to(DEV), o["xpre"].to(DEV), o["xtrue"].to(DEV)
    seen, hit, n = set(), 0, 0
    W_true = lambda t, k: (int(pos[t][0]) + int(LM.KR[k]), int(pos[t][1]) + int(LM.KC[k]))
    for t in range(1, T + 1):
        for k in range(LM.MAP):
            seen.add(W_true(t - 1, k))
        prev = {W_true(t - 1, k) for k in range(LM.MAP)}
        ks = [k for k in range(LM.MAP) if k != LM.SELF and bool(world[k]) and W_true(t, k) not in prev and W_true(t, k) in seen]
        if not ks:
            continue
        Pe = (X[:t, None] + off[wc][None]).reshape(-1, 2)                 # entries' places
        bins = torch.unique(torch.round(Pe / WIDTH), dim=0) * WIDTH
        q = xpre[t] + off[ks]
        s_bins = code.sim(q[:, None], bins[None])
        tb = torch.round((xtrue[t] + off[ks]) / WIDTH) * WIDTH
        rank = (s_bins > code.sim(q, tb)[:, None] + 1e-6).sum(1)
        present = ((bins[None] - tb[:, None]).abs().max(-1).values < 1e-3).any(1)
        hit += int(((rank < 5) & present).sum()); n += len(ks)
    return hit, n


def return_events(r):
    """Reading 2b's events (unchanged): outages of 8, 16 or 32 steps starting at movement steps that precede a return
    to old memory within 32 steps. Returns the events (start, length, return) and each world cell's first sighting."""
    T, pos = r["T"], r["pos"]
    first_seen = {}
    for t in range(T + 1):
        for k in range(LM.MAP):
            first_seen.setdefault((int(pos[t][0]) + int(LM.KR[k]), int(pos[t][1]) + int(LM.KC[k])), t)
    events, t0 = [], 9
    Ls = [8, 16, 32]
    while t0 < T - 33:
        if (pos[t0] != pos[t0 - 1]).any():
            for s in range(t0 + 1, t0 + 33):
                if any(first_seen[(int(pos[s][0]) + int(LM.KR[k]), int(pos[s][1]) + int(LM.KC[k]))] < t0 - 1 for k in range(LM.MAP)
                       if abs(int(pos[s][0]) + int(LM.KR[k]) - int(pos[s - 1][0])) > 3 or abs(int(pos[s][1]) + int(LM.KC[k]) - int(pos[s - 1][1])) > 4):
                    events.append((t0, Ls[len(events) % 3], s)); t0 = s + 17
                    break
        t0 += 1
    return events, first_seen


def event_rows(r, o, evs, first_seen, mode, light):
    """Per event: drift at the return; recovery within 16 steps after it (the online code after each step, within the
    read's width); the forward commits in [start, return + 16], each scored by whether the committed pose lands within
    the width and whether it moved the pose toward the truth (the old metric); the error after the first; and (full,
    diag) the breakdown: proposed, won, a trustworthy anchor available, a hypothesis at the true offset."""
    T, pos = r["T"], r["pos"]
    err = lambda x, t: float((x[t] - o["xtrue"][t]).abs().max())
    rows = []
    for j, (a, L, s) in enumerate(evs):
        w = slice(s, min(T + 1, s + 17))
        com = [c for c in o["commits"] if c[0] == "forward" and a <= c[1] <= s + 16]
        xt = lambda c: o["xtrue"][c[1]]
        lands = sum(int(float((c[4] - xt(c)).abs().max()) < WIDTH) for c in com)
        toward = sum(int(float((c[4] - xt(c)).norm()) < float((c[3] - xt(c)).norm())) for c in com)
        lc = None
        if light is not None:
            fs = [first_seen[(int(pos[s][0]) + int(LM.KR[k]), int(pos[s][1]) + int(LM.KC[k]))] for k in range(LM.MAP)]
            fs = [f for f in fs if f < a - 1]
            lc = float(np.median([abs(light[s] - light[f]) for f in fs])) if fs else None
        row = {"mode": mode, "first": j == 0, "t0": a, "L": L, "return": s, "drift_at_return": err(o["xpre"], s), "drifted": err(o["xpre"], s) > WIDTH,
               "recovered": any(err(o["xpost"], u) < WIDTH for u in range(s, min(T + 1, s + 17))),
               "commits": len(com), "commits_landed": lands, "commits_toward": toward,
               "error_after_first_commit": float((com[0][4] - xt(com[0])).abs().max()) if com else None,
               "dark": (bool(light[s] < 0.5) if light is not None else None), "light_change": lc}
        if mode == "full":
            row.update({k: bool(o[k][w].any()) for k in DIAG})
        rows.append(row)
    return rows


def gates(smoke=False):
    """Stage A's four gates (PLAN; gate 3 as amended 11-24 after the fourth stage A, before any result): the code, coverage
    with the sense, recognition, and enough drifted returns. Gate 3: confirmed map changes (commits, both directions)
    land within the read's width at least 0.95 of the time, and recovery within 16 steps is at least 0.35 on drifted
    returns where a trustworthy anchor exists, overall and in every band with at least 30 such returns. Reported beside
    it: all-return recovery, anchor availability, a supported hypothesis at the true offset, the old precision metric."""
    t0 = time.time()
    parts = load()
    if os.environ.get("THETA"):
        parts["theta"] = float(os.environ["THETA"])                      # a replay at another operating point
    data = train_data()
    if parts.get("tau") is None:                                         # a replay on an earlier checkpoint
        parts["tau"] = calibrate_tau(parts, data[124:128] if smoke else data[120:240], np.random.default_rng(20261126))
    res = {"code_smoke": smoke_code(parts["code"]), "calibration": parts["calib"].score(), "stage_a": parts["stats"],
           "decisions": {"admit": ADMIT, "risk": RISK, "supports": SUPPORTS, "alignment_platt": parts.get("platt"),
                         "commit_platt": parts.get("commit_platt"), "commit_gate": parts.get("commit") is not None,
                         "legacy_theta": parts["theta"]}, "tau": parts["tau"]}
    held = data[270:272] if smoke else data[270:]
    panel = torch.load(LM.DATA / "tokens_panel.pt")[:2 if smoke else 120]
    cov_eps = held[:1] + panel[:1] if smoke else held[:10] + panel[:12]
    cov = [revisit_coverage(parts, r, o) for r, o in zip(cov_eps, run_group(parts, cov_eps, "full", None))]
    res["revisit_coverage"] = sum(h for h, _ in cov) / max(sum(n for _, n in cov), 1)
    eps = held + panel
    is_panel = [False] * len(held) + [True] * len(panel)
    evs = [return_events(r) for r in eps]
    masks = []
    for r, (ev_, _) in zip(eps, evs):
        m = np.zeros(r["T"] + 1, bool)
        for a, L, s in ev_:
            m[a:a + L] = True
        masks.append(m)
    runs = {mode: run_group(parts, eps, mode, masks, diag=(mode == "full")) for mode in ("full", "none")}
    ev, coms, cand_n = [], {"forward": [], "reverse": []}, {"forward": [0, 0], "reverse": [0, 0]}
    for i, r in enumerate(eps):
        light = r["light"].numpy() if is_panel[i] else None
        for mode in ("full", "none"):
            ev += [dict(x, panel=is_panel[i]) for x in event_rows(r, runs[mode][i], evs[i][0], evs[i][1], mode, light)]
        if is_panel[i]:                                                  # every confirmed map change on the panel
            o = runs["full"][i]
            for kind, t, tg, fe, lv, pose, pc in o["cands"]:
                cand_n[kind][0] += 1; cand_n[kind][1] += int(float((pose - o["xtrue"][tg]).abs().max()) < WIDTH)
            for kind, t, f, before, after, sups in o["commits"]:
                xt = o["xtrue"][f]
                coms[kind].append({"lands": float((after - xt).abs().max()) < WIDTH, "was_right": float((before - xt).abs().max()) < WIDTH,
                                   "toward": float((after - xt).norm()) < float((before - xt).norm()), "size": float((after - before).abs().max())})
    mean = lambda xs: float(np.mean(xs)) if len(xs) else None
    full = [e for e in ev if e["mode"] == "full" and e["drifted"]]
    none = [e for e in ev if e["mode"] == "none" and e["drifted"]]
    anch = [e for e in full if e.get("right_anchor_available")]
    res["drifted_returns"] = {"full": len(full), "panel": sum(1 for e in full if e["panel"]), "with_trustworthy_anchor": len(anch)}
    nall = [e for e in ev if e["mode"] == "none"]
    res["drift_without_recognition"] = {"returns": len(nall), "drifted_share": mean([e["drifted"] for e in nall]),
                                        "drift_at_return_median": float(np.median([e["drift_at_return"] for e in nall])) if nall else None,
                                        "first_returns_drift_median": float(np.median([e["drift_at_return"] for e in nall if e["first"]])) if nall else None}
    vo = [o["vo"] for o in runs["full"] if o["vo"] != (0, 0)]
    res["tracking"] = {"enabled": bool(parts.get("vo")) and os.environ.get("VO", "1") != "0",
                       "consecutive_view_steps_used_share": (sum(u for u, _ in vo) / max(sum(a for _, a in vo), 1)) if vo else None}
    res["recall_given_anchor"] = mean([e["recovered"] for e in anch])
    res["recall_all_returns"] = mean([e["recovered"] for e in full])
    res["recall_no_recognition"] = mean([e["recovered"] for e in none])
    res["anchor_availability"] = mean([e.get("right_anchor_available", False) for e in full])
    res["commits"] = {k: {"n": len(v), "landed": mean([c["lands"] for c in v]), "toward_old_metric": mean([c["toward"] for c in v]),
                          "spoiled_a_right_pose": sum(c["was_right"] and not c["lands"] for c in v),
                          "candidates": cand_n[k][0], "candidates_that_would_land": cand_n[k][1]} for k, v in coms.items()}
    bands = {}
    for e in full:
        if e["light_change"] is None:
            continue
        b = ("dark" if e["dark"] else "day") + "/" + ("<0.02" if e["light_change"] < 0.02 else "0.02-0.1" if e["light_change"] < 0.1 else ">=0.1")
        bands.setdefault(b, []).append(e)
    res["by_band"] = {b: {"drifted": len(v), "with_anchor": sum(bool(e.get("right_anchor_available")) for e in v),
                          "recall_given_anchor": mean([e["recovered"] for e in v if e.get("right_anchor_available")]),
                          "recall_all": mean([e["recovered"] for e in v]),
                          "commits": sum(e["commits"] for e in v),
                          "commits_landed": (sum(e["commits_landed"] for e in v) / sum(e["commits"] for e in v)) if sum(e["commits"] for e in v) else None}
                      for b, v in sorted(bands.items())}
    res["breakdown_drifted_full"] = {k: mean([e[k] for e in full if k in e]) for k in DIAG + ("recovered",)}
    res["breakdown_drifted_full_day_dark"] = {lab: {k: mean([e[k] for e in full if k in e and e["dark"] is not None and e["dark"] == dk]) for k in DIAG + ("recovered",)}
                                              for lab, dk in (("day", False), ("dark", True))}
    ff, fn = [e for e in full if e["first"]], [e for e in none if e["first"]]
    res["first_returns"] = {"drifted_full": len(ff), "recall": mean([e["recovered"] for e in ff]), "recall_no_recognition": mean([e["recovered"] for e in fn]),
                            "breakdown": {k: mean([e[k] for e in ff if k in e]) for k in DIAG}}
    res["error_after_first_commit_median"] = float(np.median([e["error_after_first_commit"] for e in full if e["error_after_first_commit"] is not None])) if any(e["error_after_first_commit"] is not None for e in full) else None
    pf = [e for e in ev if e["mode"] == "full" and e["panel"]]; pn = [e for e in ev if e["mode"] == "none" and e["panel"]]
    pairs = [(a, b) for a, b in zip(pf, pn) if b["drifted"]]
    assert all(a["t0"] == b["t0"] and a["return"] == b["return"] for a, b in zip(pf, pn))
    res["paired_panel"] = {"control_drifted": len(pairs), "rescued": sum(a["recovered"] and not b["recovered"] for a, b in pairs),
                           "spoiled": sum(b["recovered"] and not a["recovered"] for a, b in pairs)}
    ok_bands = [v for v in res["by_band"].values() if v["with_anchor"] >= 30]
    landed = [c["lands"] for v in coms.values() for c in v]
    res["gates"] = {"1_code": res["code_smoke"]["pass"], "2_coverage": res["revisit_coverage"] >= 0.95,
                    "3_recognition": bool(len(landed) > 0 and mean(landed) >= 0.95
                                          and all((v["landed"] is None or v["landed"] >= 0.95) for v in res["commits"].values())
                                          and (res["recall_given_anchor"] or 0) >= 0.35
                                          and all((v["recall_given_anchor"] or 0) >= 0.35 for v in ok_bands)),
                    "4_drifted_returns": res["drifted_returns"]["panel"] >= 200}
    res["seconds"] = time.time() - t0
    (HERE / ("gates_v2_smoke.json" if smoke else os.environ.get("GATES_OUT", "gates_v2.json"))).write_text(json.dumps({"summary": res, "events": ev}, indent=1, default=float) + "\n")
    print(json.dumps(res, indent=1, default=float), flush=True)


if __name__ == "__main__":
    {"smoke": lambda: (stage_a(smoke=True), gates(smoke=True)), "stage_a": lambda: stage_a(), "gates": gates,
     "stage_a_commit": lambda: stage_a_commit(sys.argv[2]), "stage_a_commit_motion": lambda: stage_a_commit(sys.argv[2], motion=True),
     "smoke_commit": lambda: stage_a_commit(sys.argv[2], motion=True, smoke=True)}[sys.argv[1]]()
