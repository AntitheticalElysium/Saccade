"""The place memory (AGENT.md decision 6, simplified 11-25), and its stage A and gates.

The loop, per frame of each stream:
1. move: the location code takes the step of the sensed motion through a learned transition (dreams: the motion model's
   sample). The camera is a learned code offset per screen cell;
2. recall: the world's read (PlaceMemory.read) brings earlier sightings into reach by the code, what is seen and
   recency, each with its code difference;
3. (the world draws the frame: world.py);
4. remember: the frame's code, tokens, view key and lighting are stored (PlaceMemory.write).
Tracking, recognition, trust and repair are shelved (the motion sense is always present in Classic); their code is in
20261124_learned_location at commit 3616cd54.

Stage A learns the location code, the motion model (learned prototype moves) and the view key. The camera calibration
is the first stage A's. Every size and learning setting is in config.yaml with its source. Simulator positions enter
only as the declared motion sensor (their difference) and in scoring.

    MAMBA_DETERMINISTIC=1 LOC_DEVICE=cuda JAX_PLATFORMS=cpu PYTHONPATH=$PWD .venv/bin/python -m \
        artifacts.experiments.20261125_place_memory.place smoke | stage_a | gates | profile
"""
import importlib, json, math, os, sys, time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

LM = importlib.import_module("artifacts.experiments.20261123_located_memory.memory")
PR, S2, D, M = LM.PR, LM.S2, LM.D, LM.M
HERE = Path(__file__).resolve().parent
RUN = HERE / "run"
FIRST = HERE.parent / "20261124_learned_location" / "run" / "location.pt"   # the first stage A: camera calibration, frequencies
CFG = yaml.safe_load((HERE / "config.yaml").read_text())
DEV = torch.device(os.environ.get("LOC_DEVICE", "cuda" if torch.cuda.is_available() else "cpu"))
NCELL, MAP = 81, LM.MAP
PH, KEY = CFG["code"]["phases"], CFG["view_key"]["size"]
RC = CFG["read"]
KC_, BUDGET, NOM, POOL = RC["slots"], tuple(RC["cue_budgets"]), RC["nominate"], RC["pool"]
FEAT = 5 + 16 + 1 + 8 + 64 + 1 + 9 + PH + 1 + 1 + 1    # age, token, write conf, light, fine, flag, crop, rel code, sim, unc, dream
REL = slice(104, 104 + PH)                              # the code difference (the read's learned map, then cos/sin)
WIDTH, CELL = 0.5, 1.0                                  # half the camera code's spacing, and the spacing (set_scale)
LANES = 32                                              # episodes stepped together on the GPU in stage A's gates (engineering)

# ---------------------------------------------------------------- data and the motion sensor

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


# ---------------------------------------------------------------- the camera calibration (the first stage A's)

class Calibration:
    """Each screen cell's offset and whether it shows the world, from the agent's own token correspondences under
    sensed motion (Pierce & Kuipers 1997): reciprocal best matches between all 81 cells, then a robust L1 fit of
    o_k - o_k' = d over the largest connected component of links. The camera model the user chose (11-24, option 3)."""

    def __init__(self):
        self.S, self.N = {}, {}
        self.offset = torch.zeros(NCELL, 2)
        self.world = torch.zeros(NCELL, dtype=torch.bool)
        self.versions = []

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
        self.S = {tuple(float(x) for x in k.strip("()").split(",")): v.cpu() for k, v in st["S"].items()}
        self.N = {tuple(float(x) for x in k.strip("()").split(",")): v for k, v in st["N"].items()}

    def score(self):
        """Agreement with the renderer (scoring only)."""
        truth = torch.stack([LM.KR[:MAP].float(), LM.KC[:MAP].float()], -1)
        mapc = torch.arange(MAP) != LM.SELF
        common = self.world[:MAP] & mapc
        dif = self.offset[:MAP][common] - truth[common]
        const = dif.median(0).values
        return {"world_cells": int(self.world.sum()), "map_cells_world": int(common.sum()), "map_cells_expected": int(mapc.sum()),
                "nonmap_flagged_world": int(self.world[MAP:].sum() + int(self.world[LM.SELF])),
                "offsets_exact_up_to_constant": float(((dif - const).abs() < 0.05).all(1).float().mean()) if common.any() else 0.0}


# ---------------------------------------------------------------- the location code

class Code(nn.Module):
    """The location code, the only location state. A frame's code is PH unwrapped phases; the transition turns the body's
    sensed or predicted motion m into a step W m (commuting rotations with learned frequencies: Gao et al. 2019's form,
    TEM-t's learned action-driven transition). The camera is a learned code offset psi per screen cell. Similarity is the
    mean cosine of the phase differences; dec reads a code change back through the transition (the motion that would
    produce it), the code's own metric for tolerances."""

    def __init__(self, seed=20261124):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        per = torch.exp(torch.empty(PH).uniform_(math.log(2.0), math.log(64.0), generator=g))
        ang = torch.empty(PH).uniform_(0, 2 * math.pi, generator=g)
        self.W = nn.Parameter(torch.stack([torch.cos(ang), torch.sin(ang)], -1) * (2 * math.pi / per)[:, None])
        self.psi = nn.Parameter(torch.zeros(NCELL, PH))

    def step(self, m):
        return m @ self.W.T

    def wp(self):
        v = (self.W._version, self.W.data_ptr())
        if getattr(self, "_wpv", None) != v:
            self._wp = torch.linalg.pinv(self.W.detach().float()); self._wpv = v
        return self._wp

    def dec(self, th):
        return th @ self.wp().T

    def sim(self, a, b):
        return torch.cos(a - b).mean(-1)

    def spacing(self, calib):
        """The camera code's spacing: the median over the view's world cells of the nearest other cell's relation."""
        cells = torch.nonzero(calib.world.cpu())[:, 0].to(self.psi.device)
        with torch.no_grad():
            ps = self.psi[cells]
            d = self.dec(ps[None] - ps[:, None]).abs().amax(-1)
            d.fill_diagonal_(float("inf"))
            return float(d.min(-1).values.median())


def set_scale(code, calib):
    """The tolerance relative to the learned camera code: the spacing, and WIDTH half of it."""
    global WIDTH, CELL
    sp = code.spacing(calib)
    CELL, WIDTH = sp, sp / 2
    return sp


def tables(parts):
    """The view's world cells, and a lookup of how many of them two views share given their relative motion (pairs of
    cells binned by their camera-code relation read back through the transition, at WIDTH). Recomputed when the code or
    the world changes."""
    calib, code = parts["calib"], parts["code"]
    sig = (int(calib.world.sum()), code.psi._version, code.W._version, id(code), WIDTH)
    cached = getattr(code, "_tables", None)
    if cached is not None and cached[0] == sig:
        return cached[1]
    cells = torch.nonzero(calib.world.cpu())[:, 0]
    with torch.no_grad():
        ps = code.psi.detach()[cells.to(code.psi.device)].float()
        dd = code.dec((ps[None, :] - ps[:, None]).reshape(-1, PH)).cpu()
    q = torch.round(dd / WIDTH).long()
    uniq, inv = torch.unique(q, dim=0, return_inverse=True)
    lo = uniq.min(0).values
    span = uniq.max(0).values - lo + 1
    lut = torch.full((int(span[0]), int(span[1])), -1, dtype=torch.long)
    lut[uniq[:, 0] - lo[0], uniq[:, 1] - lo[1]] = torch.arange(len(uniq))
    tab = {"cells": cells.to(DEV), "NP": torch.bincount(inv, minlength=len(uniq)).to(DEV), "lut": lut.to(DEV), "lo": lo.to(DEV),
           "world": calib.world.cpu().to(DEV)}
    code._tables = (sig, tab)
    return tab


def overlap(tab, dx):
    """World cells shared by two views whose motions differ by dx [..., 2] (the later minus the earlier)."""
    q = torch.round(dx / WIDTH).long() - tab["lo"]
    hi = torch.tensor(tab["lut"].shape, device=dx.device)
    ok = (q >= 0).all(-1) & (q < hi).all(-1)
    b = tab["lut"][torch.minimum(q.clamp(min=0), hi - 1)[..., 0], torch.minimum(q.clamp(min=0), hi - 1)[..., 1]]
    return torch.where(ok & (b >= 0), tab["NP"][b.clamp(min=0)], torch.zeros_like(b))


def train_code(data, calib, W0=None):
    """The location code learned by the decision it serves: which stored sightings show the same place as this one.
    InfoNCE over sightings (a frame's world cell): a query against another sighting of the same world place (the same
    sensed position at the sensor's declared resolution, through the calibrated cells, in hindsight), and other places,
    half of them from nearby frames. A sighting's code is W x_f + psi[c]. W starts from W0 (the first stage A's
    frequencies), psi from W0 applied to the calibrated offsets; both are learned."""
    c = CFG["code"]
    steps, nq, nneg, tau, near, res = c["steps"], c["queries"], c["negatives"], c["temperature"], c["near_window"], CFG["sensor"]["motion_resolution"]
    code = Code().to(DEV)
    cells = torch.nonzero(calib.world)[:, 0]
    nW = len(cells)
    off = calib.offset[cells].float()
    c0 = (off - torch.round(off / res) * res).median(0).values           # the offsets' common fractional shift
    with torch.no_grad():
        if W0 is not None:
            code.W.copy_(W0.to(DEV))
        code.psi[cells.to(DEV)] = off.to(DEV) @ code.W.T
    X, H, EP, ES, EL, TT = [], [], [], [], [], []
    n0 = 0
    for e, r in enumerate(data):
        x = torch.cumsum(sensed(r), 0)
        pl = torch.round((x[:, None] + off[None] - c0) / res).long().reshape(-1, 2)   # the place each sighting shows
        X.append(x.repeat_interleave(nW, 0))
        H.append((e * 10 ** 12 + (pl[:, 0] + 500000) * 10 ** 6 + pl[:, 1] + 500000).numpy())
        EP.append(np.full(len(pl), e)); ES.append(n0); EL.append(len(pl)); TT.append(r["T"]); n0 += len(pl)
    X = torch.cat(X).to(DEV); H = np.concatenate(H); EP = np.concatenate(EP)
    ES, EL, TT = np.array(ES), np.array(EL), np.array(TT)
    C = np.tile(np.arange(nW), n0 // nW)
    order = np.argsort(H, kind="stable")
    uh, start, inv_s, count = np.unique(H[order], return_index=True, return_inverse=True, return_counts=True)
    ginv = np.empty(n0, np.int64); ginv[order] = inv_s
    elig = np.nonzero(count[ginv] >= 2)[0]
    Ht = torch.as_tensor(H, device=DEV)
    cell_of = cells.to(DEV)[torch.as_tensor(C, device=DEV)]
    sc = lambda i: X[i] @ code.W.T + code.psi[cell_of[i]]
    opt = torch.optim.Adam(code.parameters(), lr=c["lr"])
    g = np.random.default_rng(1)
    for s_ in range(steps):
        q = g.choice(elig, nq)
        gq = ginv[q]
        k = g.integers(0, count[gq])
        pos = order[start[gq] + k]
        same = pos == q
        pos[same] = order[start[gq][same] + (k[same] + 1) % count[gq][same]]
        e = EP[q]
        rnd = ES[e][:, None] + (g.random((nq, nneg // 2)) * EL[e][:, None]).astype(np.int64)
        fq = (q - ES[e]) // nW
        fn = np.clip(fq[:, None] + g.integers(-near, near + 1, (nq, nneg - nneg // 2)), 0, TT[e][:, None])
        nearr = ES[e][:, None] + fn * nW + g.integers(0, nW, (nq, nneg - nneg // 2))
        neg = np.concatenate([rnd, nearr], 1)
        qi, pi_, ni = (torch.as_tensor(a, device=DEV) for a in (q, pos, neg))
        cq, cp, cn = sc(qi), sc(pi_), sc(ni.reshape(-1)).view(nq, nneg, PH)
        sp = code.sim(cq, cp)
        sn = code.sim(cq[:, None], cn).masked_fill(Ht[ni] == Ht[qi][:, None], -float("inf"))
        logits = torch.cat([sp[:, None], sn], -1) / tau
        loss = F.cross_entropy(logits, torch.zeros(nq, dtype=torch.long, device=DEV))
        opt.zero_grad(); loss.backward(); opt.step()
        if s_ % 500 == 0 or s_ == steps - 1:
            print(f"code step {s_} loss {float(loss):.4f} top1 {float((logits.argmax(-1) == 0).float().mean()):.3f}", flush=True)
    return code.eval().requires_grad_(False)


def smoke_code(code):
    """The code's own consistency: a closed loop returns to its start, order doesn't matter, steps compose, decoding
    inverts the transition."""
    g = torch.Generator().manual_seed(0)
    m = torch.randint(-1, 2, (200, 2), generator=g).float().to(DEV)
    with torch.no_grad():
        loop = (code.step(m).sum(0) + code.step(-m).sum(0)).abs().max()
        order = (code.step(m).sum(0) - code.step(m.flip(0)).sum(0)).abs().max()
        comp = (code.step(m[:5].sum(0)) - code.step(m[:5]).sum(0)).abs().max()
        dec = (code.dec(code.step(m)) - m).abs().max()
    res = {"closed_loop_max": float(loop), "order_max": float(order), "composition_max": float(comp), "decode_max": float(dec)}
    res["pass"] = all(v < 1e-3 for v in res.values())
    return res


# ---------------------------------------------------------------- the motion model

def box_logprob(lp, mu, ls, x, h):
    """log P(|δ - x|∞ < h) for a mixture of diagonal Gaussians (log weights lp [N, K], means mu and log spreads ls
    [N, K, 2]) at points x [N, ..., 2]: the probability of landing within the location's tolerance h of x."""
    N, K = lp.shape
    shp = (N,) + (1,) * (x.dim() - 2) + (K,)
    mu_, sd_ = mu.reshape(shp + (2,)), ls.exp().reshape(shp + (2,))
    xs = x[..., None, :]
    Phi = lambda z: 0.5 * (1 + torch.erf(z / math.sqrt(2)))
    m = (Phi((xs + h - mu_) / sd_) - Phi((xs - h - mu_) / sd_)).prod(-1)
    return torch.logsumexp(lp.reshape(shp) + m.clamp_min(1e-30).log(), -1)


def fit_prototypes(Dm, k, iters=50, seed=0):
    """Prototype moves fitted to the agent's sensed displacements Dm [N, 2]: k-means (Lloyd's iterations from a k-means++
    start, on the distinct displacements weighted by count) with a codebook of k, identical prototypes merged. Nothing is
    assumed about the motion's values: in Classic they come out as its distinct moves. Returns the prototypes and each
    one's residual scale per axis (the root mean square of its members' deviations)."""
    U, W = torch.unique(Dm.float(), dim=0, return_counts=True)
    W = W.float()
    k = min(k, len(U))
    g = torch.Generator().manual_seed(seed)
    C = U[torch.multinomial(W, 1, generator=g)]
    while len(C) < k:
        d2 = (U[:, None] - C[None]).pow(2).sum(-1).amin(-1)
        C = torch.cat([C, U[torch.multinomial(W * d2 + 1e-12, 1, generator=g)]])
    for _ in range(iters):
        a = (U[:, None] - C[None]).pow(2).sum(-1).argmin(-1)
        C = torch.stack([(U[a == j] * W[a == j, None]).sum(0) / W[a == j].sum() if (a == j).any() else C[j] for j in range(len(C))])
    C = torch.unique(torch.round(C * 1e6) / 1e6, dim=0)                  # identical prototypes merge
    a = (U[:, None] - C[None]).pow(2).sum(-1).argmin(-1)
    S = torch.stack([((U[a == j] - C[j]).pow(2) * W[a == j, None]).sum(0).div(W[a == j].sum()).sqrt() if (a == j).any()
                     else torch.zeros(2) for j in range(len(C))])
    return C, S


class Motion(nn.Module):
    """p(δ | view, lighting, command) as learned prototype moves, each with an offset and a spread (AGENT.md decision 6
    point 1; BeT's form, Shafiullah et al. 2022). A classifier over the prototypes reads the view, the lighting and the
    command; the offset and the spread are learned on the prototype that happened, in units of that prototype's own
    observed residual scale, so a prototype the sense never deviated from has neither (Classic's moves). The spread is
    fitted by its own head on features it can't change (in the shared network it starved the classifier, 11-25)."""

    def __init__(self, protos, scale):
        super().__init__()
        self.register_buffer("protos", protos.float().clone())
        self.register_buffer("scale", scale.float().clone())
        h = CFG["motion"]["hidden"]
        self.net = nn.Sequential(nn.Linear(NCELL * 16 + 8 + 17, h), nn.GELU(), nn.Linear(h, h), nn.GELU(), nn.Linear(h, len(protos) * 3))
        self.spread = nn.Linear(h, len(protos) * 2)

    def forward(self, p, v, a):
        h = self.net[:-1](torch.cat([p.flatten(1).float(), v.float(), F.one_hot(a.clamp(min=0), 17).float()], -1))
        o = self.net[-1](h).view(-1, len(self.protos), 3)
        sd = self.scale * self.spread(h.detach()).view(-1, len(self.protos), 2).clamp(-7, 3).exp() + 1e-4   # numerical floor
        return o[..., 0].log_softmax(-1), self.protos + self.scale * o[..., 1:3], sd.log()

    def loss(self, p, v, a, d):
        """Which prototype happened (cross-entropy); its offset (squared error, BeT's masked loss); its spread."""
        lp, mu, ls = self(p, v, a)
        i, k = torch.arange(len(d), device=d.device), (d[:, None] - self.protos).abs().amax(-1).argmin(-1)
        r = d - mu[i, k]
        return -lp[i, k] + r.pow(2).sum(-1) + (0.5 * (r.detach() / ls[i, k].exp()) ** 2 + ls[i, k]).sum(-1)

    def mode(self, p, v, a):
        """The prototype move most likely to land within the location's tolerance, and the total variance."""
        lp, mu, ls = self(p, v, a)
        w = lp.exp()
        m = (w[..., None] * mu).sum(1)
        var = ((w[..., None] * (ls.exp() ** 2 + mu ** 2)).sum(1) - m ** 2).sum(-1)
        return mu[torch.arange(len(mu)), box_logprob(lp, mu, ls, mu, WIDTH).argmax(-1)], var

    def sample(self, p, v, a, gen):
        lp, mu, ls = self(p, v, a)
        c = torch.multinomial(lp.exp(), 1, generator=gen)[:, 0]
        i = torch.arange(len(mu), device=mu.device)
        return mu[i, c] + ls[i, c].exp() * torch.randn(mu[i, c].shape, device=mu.device, generator=gen)


def train_motion(data):
    """The motion model, taught by the motion sense: prototypes fitted to the sensed displacements, then Motion's loss."""
    c = CFG["motion"]
    X = [(r["p"][:-1].float(), r["v"][:-1].float(), r["prev_action"][1:], sensed(r)[1:]) for r in data]
    P, V, A, Dd = (torch.cat([x[i] for x in X]) for i in range(4))
    mot = Motion(*fit_prototypes(Dd, c["prototypes"])).to(DEV)
    print("motion prototypes", json.dumps({"protos": mot.protos.cpu().tolist(), "scale": mot.scale.cpu().tolist()}), flush=True)
    opt = torch.optim.Adam(mot.parameters(), lr=c["lr"])
    g = torch.Generator().manual_seed(0)
    for ps in range(c["passes"]):
        perm = torch.randperm(len(P), generator=g); tot = 0.0
        for i in range(0, len(P), c["batch"]):
            b = perm[i:i + c["batch"]]
            loss = mot.loss(P[b].to(DEV), V[b].to(DEV), A[b].to(DEV), Dd[b].to(DEV)).mean()
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(mot.net.parameters(), c["clip"])
            opt.step(); tot += float(loss.detach()) * len(b)
        print(f"motion pass {ps} loss {tot / len(P):.4f}", flush=True)
    return mot


def motion_check(mot, data):
    """On held-out episodes: the log probability of landing within the tolerance of the sensed motion; how often the most
    likely move is right (movement commands, blocked ones, the rest); and displacements over the dreams' horizon sampled
    with the real views as inputs: the median error and the share within tolerance."""
    H, draws = CFG["motion"]["select_horizon"], CFG["motion"]["select_draws"]
    P = torch.cat([r["p"][:-1].float() for r in data]); V = torch.cat([r["v"][:-1].float() for r in data])
    A = torch.cat([r["prev_action"][1:] for r in data]); Dd = torch.cat([sensed(r)[1:] for r in data])
    with torch.no_grad():
        mode = torch.cat([mot.mode(P[i:i + 4096].to(DEV), V[i:i + 4096].to(DEV), A[i:i + 4096].to(DEV))[0].cpu() for i in range(0, len(P), 4096)])
        outs = [mot(P[i:i + 4096].to(DEV), V[i:i + 4096].to(DEV), A[i:i + 4096].to(DEV)) for i in range(0, len(P), 4096)]
    right = (mode - Dd).abs().amax(-1) < WIDTH
    move = (A >= 1) & (A <= 4)                                          # Classic's movement commands (scoring only)
    blocked = move & (Dd.abs().sum(-1) == 0)
    lp, mu, ls = (torch.cat([o[k] for o in outs]).cpu() for k in range(3))
    box = box_logprob(lp, mu, ls, Dd, WIDTH).exp()
    errs, k0 = [], 0
    for r in data:
        n = r["T"]
        for dr in range(draws):
            with torch.no_grad():
                smp = mot.sample(P[k0:k0 + n].to(DEV), V[k0:k0 + n].to(DEV), A[k0:k0 + n].to(DEV),
                                 torch.Generator(device=DEV).manual_seed(11 + k0 + 100003 * dr)).cpu()
            for w0 in range(0, n - H + 1, H):
                errs.append(float((smp[w0:w0 + H].sum(0) - Dd[k0 + w0:k0 + w0 + H].sum(0)).abs().max()))
        k0 += n
    res = {"within_tolerance_loglik": float(box.clamp_min(1e-30).log().mean()), "movement_right": float(right[move].float().mean()),
           "blocked_right": float(right[blocked].float().mean()), "other_right": float(right[~move].float().mean()),
           "sampled_horizon_error_median": float(np.median(errs)) if errs else None,
           "sampled_horizon_within_tolerance": float(np.mean(np.array(errs) < WIDTH)) if errs else None}
    print("motion check", json.dumps(res), flush=True)
    return res


def motion_restarts(fit, val):
    """The motion model from the predeclared restarts: the one whose sampled displacement over the dreams' horizon lands
    within tolerance most often on validation episodes it never trained on; the one-step score breaks ties."""
    best, rep = None, []
    for sd in CFG["motion"]["restarts"]:
        torch.manual_seed(sd)
        mot = train_motion(fit).eval().requires_grad_(False)
        chk = motion_check(mot, val)
        rep.append(dict(chk, seed=sd))
        key = (chk["sampled_horizon_within_tolerance"], chk["within_tolerance_loglik"])
        if best is None or key > best[0]:
            best = (key, mot, sd)
    return best[1], {"restarts": rep, "chosen_seed": best[2]}


# ---------------------------------------------------------------- the view key

class ViewKey(nn.Module):
    """The key of a whole view: an orderless pool over its world cells (token with the lighting), so that overlapping
    views seen from different places can match."""

    def __init__(self):
        super().__init__()
        h = CFG["view_key"]["hidden"]
        self.cell = nn.Sequential(nn.Linear(16 + 8, h), nn.GELU(), nn.Linear(h, h))
        self.out = nn.Sequential(nn.GELU(), nn.Linear(h, h), nn.GELU(), nn.Linear(h, KEY))

    def forward(self, tok, light):
        """tok [N, n, 16], light [N, 8] -> [N, KEY] unit vectors."""
        h = self.cell(torch.cat([tok.float(), light.float()[:, None].expand(-1, tok.shape[1], -1)], -1))
        return F.normalize(self.out(h.mean(1)), dim=-1)


def train_view_key(data, parts):
    """The view key, learned so that views are similar in proportion to the world they share (11-25: soft targets, no
    threshold). For a query view, earlier views sampled across its episode; the target over them is proportional to
    their shared world cells (by the agent's own sensed motion, in hindsight). Cross-entropy against those targets."""
    c = CFG["view_key"]
    steps, nq, nc, tau = c["steps"], c["queries"], c["candidates"], c["temperature"]
    tab = tables(parts)
    cells = tab["cells"].cpu()
    eps = [r for r in data if r["T"] > 1]
    T = torch.tensor([r["T"] for r in eps]); S0 = torch.cat([torch.zeros(1, dtype=torch.long), torch.cumsum(T + 1, 0)[:-1]])
    Xf = torch.cat([torch.cumsum(sensed(r), 0) for r in eps]).to(DEV)
    TOK = torch.cat([r["p"][:, cells] for r in eps]).to(DEV).half(); VV = torch.cat([r["v"] for r in eps]).to(DEV).float()
    key = ViewKey().to(DEV)
    opt = torch.optim.Adam(key.parameters(), lr=c["lr"])
    g = torch.Generator().manual_seed(2)
    for s_ in range(steps):
        e = torch.randint(len(eps), (nq,), generator=g)
        t = 1 + (torch.rand(nq, generator=g) * T[e]).long().clamp(max=T[e] - 1)        # a query frame with a past
        f = (torch.rand(nq, nc, generator=g) * t[:, None]).long()                      # earlier frames, uniform
        qi, fi = (S0[e] + t).to(DEV), (S0[e][:, None] + f).to(DEV)
        w = overlap(tab, Xf[qi][:, None] - Xf[fi]).float()                             # shared world cells [nq, nc]
        keep = w.sum(-1) > 0
        tgt = w / w.sum(-1, keepdim=True).clamp(min=1)
        kq, kc = key(TOK[qi], VV[qi]), key(TOK[fi.reshape(-1)], VV[fi.reshape(-1)]).view(nq, nc, KEY)
        logits = torch.einsum("qd,qnd->qn", kq, kc) / tau
        loss = -(tgt * logits.log_softmax(-1)).sum(-1)[keep].mean()
        opt.zero_grad(); loss.backward(); opt.step()
        if s_ % 500 == 0 or s_ == steps - 1:
            top = torch.gather(w, 1, logits.argmax(-1, keepdim=True))[:, 0][keep]
            print(f"view key step {s_} loss {float(loss):.4f} top-ranked view shares {float(top.mean()):.1f} cells "
                  f"(best {float(w.max(-1).values[keep].mean()):.1f})", flush=True)
    return key.eval().requires_grad_(False)


# ---------------------------------------------------------------- the memory

def read_core(TH, wm, vkey, tok_, unc_, light_, win_, g_, dream_, psi, wp, cells, world, t, xq, unc_now, width, cap, k1, k2, k3):
    """The world's read for frame t [B] drawn at code xq [B, PH], on the stored frames given [B, F, ...] (associative,
    no coordinate cutoff). The sightings written before t are brought into reach by three cues:
    - the code, per drawn cell: the views whose code is most similar to the drawn view's (NOM first, then one view per
      place, newest first on ties: a pool of POOL places), and in them each drawn cell's most similar sightings, at most
      k1, one per view;
    - what is seen: the views whose key is nearest that of the latest frame (available before the target);
    - recency: the latest views.
    For the last two, the candidate is the view's cell whose code best matches the drawn cell's. A view is offered to a
    drawn cell once. Each candidate carries its code difference (the read's relative code) and similarity, ordered by
    similarity. A pure function of its tensors, so it compiles. Returns the features [B, 63, KC_, FEAT] and the
    candidates' frames, cells and validity [B, 63, K]."""
    B, Fm = TH.shape[:2]
    dev = TH.device
    bi = torch.arange(B, device=dev)
    fr_ = torch.arange(Fm, device=dev)
    valid = (fr_[None] < t[:, None]) & wm.any(-1)
    rec = 1e-6 * fr_.float() / cap                                       # exact ties: newer first
    q = xq[:, None] + psi[:MAP][None]                                    # [B, 63, PH]
    qc, qs = q.cos(), q.sin()
    held = torch.zeros(B, MAP, Fm, dtype=torch.bool, device=dev)
    dec = lambda th: th @ wp.T

    def match(views, vok):
        E = TH[bi[:, None], views][:, :, None] + psi[cells][None, None]
        wmc = wm[bi[:, None], views][:, :, cells] & vok[..., None]
        sim = (torch.einsum("bcp,bknp->bckn", qc, E.cos()) + torch.einsum("bcp,bknp->bckn", qs, E.sin())) / PH
        return sim.masked_fill(~wmc[:, None], -float("inf")).max(-1)

    F_parts, C_parts, S_parts = [], [], []
    nheld = 0
    if k1:
        s1 = (torch.cos(TH - xq[:, None]).mean(-1) + rec).masked_fill(~valid, -float("inf"))
        kk = min(NOM, Fm)
        sv, si = s1.topk(kk, dim=-1)
        okk = torch.isfinite(sv)
        Dv = dec(torch.gather(TH, 1, si[..., None].expand(-1, -1, PH)))
        close = (Dv[:, :, None] - Dv[:, None]).abs().amax(-1) < width
        earlier = torch.ones(kk, kk, dtype=torch.bool, device=dev).tril(-1)
        first = okk & ~(close & earlier & okk[:, None, :]).any(-1)
        order = torch.argsort((~first).to(torch.int8), dim=-1, stable=True)[:, :POOL]
        pool, pok = torch.gather(si, 1, order), torch.gather(first, 1, order)
        sb, nb = match(pool, pok)
        kq = min(k1, pool.shape[1])
        sv1, j1 = sb.topk(kq, dim=-1)
        f1 = torch.gather(pool[:, None].expand(-1, MAP, -1), 2, j1)
        held = held | torch.zeros_like(held).scatter(2, f1, torch.isfinite(sv1)); nheld = kq
        F_parts.append(f1); C_parts.append(torch.gather(nb, 2, j1)); S_parts.append(sv1)
    for k, which in ((k2, "seen"), (k3, "recent")):
        if k:
            if which == "seen":
                s = torch.einsum("bd,bfd->bf", vkey[bi, (t - 1).clamp(min=0)], vkey) + rec
            else:
                s = fr_.float()[None].expand(B, -1)
            s = s.masked_fill(~valid, -float("inf"))
            sv, si = s.topk(min(k + nheld, Fm), dim=-1)
            vok = torch.isfinite(sv)
            sb, nb = match(si, vok)
            fs = si[:, None].expand(-1, MAP, -1)
            free = vok[:, None] & ~torch.gather(held, 2, fs)
            Kp = si.shape[1]
            keep = free & (free.cumsum(-1) <= k)
            ks = min(k, Kp)
            j = torch.where(keep, Kp - torch.arange(Kp, device=dev), 0).topk(ks, dim=-1).indices
            kj, fj = torch.gather(keep, 2, j), torch.gather(fs, 2, j)
            held = held | torch.zeros_like(held).scatter(2, fj, kj); nheld += ks
            F_parts.append(fj); C_parts.append(torch.gather(nb, 2, j))
            S_parts.append(torch.gather(sb, 2, j).masked_fill(~kj, -float("inf")))
    f_, nb, sb = torch.cat(F_parts, -1), torch.cat(C_parts, -1), torch.cat(S_parts, -1)
    K = f_.shape[-1]
    ok = torch.isfinite(sb) & world[None, :, None]
    sb = torch.where(ok, sb, torch.full_like(sb, -2.0))
    s_, so = sb.sort(-1, descending=True)
    ok, nb, f_ = torch.gather(ok, 2, so), torch.gather(nb, 2, so), torch.gather(f_, 2, so)
    c_ = cells[nb]
    bi3 = bi[:, None, None]
    agef = PR.age_features((t[:, None, None] - f_).float(), ok)
    tok = tok_[bi3, f_, c_].float()
    wconf = (1 / (1 + unc_[bi3, f_]))[..., None]
    light = light_[bi3, f_]
    hitj = win_[bi3, f_] == c_[..., None]
    fpres = hitj.any(-1) & ok
    j = hitj.float().argmax(-1)
    fine = g_[bi3, f_, j].float() * fpres[..., None]
    crop = F.one_hot(j, 9).float() * fpres[..., None]
    rel = TH[bi3, f_] + psi[c_] - q[:, :, None]
    unc = unc_now[:, None, None, None].expand(-1, MAP, K, 1)
    dre = dream_[bi3, f_].float()[..., None]
    f = torch.cat([agef, tok, wconf, light, fine, fpres[..., None].float(), crop, rel, s_[..., None], unc, dre], -1)
    out = torch.zeros(B, MAP, KC_, FEAT, device=dev)
    out[:, :, :K] = f * ok[..., None]
    return out, f_, c_, ok


READ = read_core           # compiled, it is not equivalent (11-25: fused arithmetic changes the near-ties it ranks by)


class PlaceMemory:
    """B streams (lanes), capacity C frames each, on the GPU. Each frame stores its code, its world cells' tokens, its
    view key, lighting, the eye's fine tokens and window, and the uncertainty of its code (zero when the motion was
    sensed). predict moves, read recalls, write remembers. graphs: the read replayed as a CUDA graph per bucket (one
    long-lived memory, as in training: the same kernels, so identical results, without their launch cost)."""

    def __init__(self, parts, B, C, graphs=False):
        self.p, self.B, self.C = parts, B, C
        self.graphs, self._graphs, self._pool = graphs, {}, (torch.cuda.graph_pool_handle() if graphs else None)
        code = parts["code"]
        self.Wt, self.wp, self.psi = code.W.detach().T.contiguous(), code.wp().detach(), code.psi.detach()
        z = lambda *s, dt=torch.float32: torch.zeros(*s, device=DEV, dtype=dt)
        self.TH, self.unc, self.vkey = z(B, C, PH), z(B, C), z(B, C, KEY)
        self.wm, self.dream = z(B, C, NCELL, dt=torch.bool), z(B, C, dt=torch.bool)
        self.tok, self.light = z(B, C, NCELL, 16, dt=torch.float16), z(B, C, 8)
        self.g, self.win = z(B, C, 9, 64, dt=torch.float16), torch.full((B, C, 9), -1, dtype=torch.long, device=DEV)
        self.path, self.var, self.motion_used = z(B, PH), z(B), z(B, 2)
        self.n = z(B, dt=torch.long)
        self.frames = torch.arange(C, device=DEV)
        self.last_read = None
        self.frame = None                                                # the latest frame index, from the host (run_lanes)

    def reset(self, lanes):
        if not len(lanes):
            return
        for a in (self.TH, self.unc, self.vkey, self.wm, self.dream, self.tok, self.light, self.g, self.path, self.var, self.motion_used, self.n):
            a[lanes] = 0
        self.win[lanes] = -1

    def step_code(self, m):
        return m @ self.Wt

    def dec(self, th):
        return th @ self.wp.T

    def put(self, arr, t, val, act):
        """arr[lane, t[lane]] = val for the lanes in act, without a host sync."""
        bi = torch.arange(self.B, device=DEV)
        arr[bi, t] = torch.where(act.view(-1, *([1] * (val.dim() - 1))), val.to(arr.dtype), arr[bi, t])

    def predict(self, t, a, d, sensed=None, active=None):
        """Move: frame t [B]'s code is the previous code plus the step of the sensed motion d [B, 2] (motion units), or,
        where sensed [B] is False, of the motion model's most likely move, whose variance accumulates. sensed None: every
        lane sensed (Classic), and the motion model isn't run. active [B]: the lanes stepping (None: all); the others keep
        their code (11-26: training's StreamBatch passes t = 0 for lanes not stepping, which reset their codes to zero
        mid-episode about every 240 frames; the 11-24 code committed the path only for active lanes)."""
        if sensed is None:
            m, var = d, torch.zeros(self.B, device=DEV)
        else:
            bi, tp = torch.arange(self.B, device=DEV), (t - 1).clamp(min=0)
            mode, v = self.p["motion"].mode(self.tok[bi, tp].float(), self.light[bi, tp], a)
            m, var = torch.where(sensed[:, None], d, mode), torch.where(sensed, torch.zeros_like(v), v)
        self.motion_used = m
        start = (t == 0)
        path = torch.where(start[:, None], torch.zeros_like(self.path), self.path + self.step_code(m))
        var = torch.where(start, torch.zeros_like(self.var), self.var + var)
        if active is not None:
            path, var = torch.where(active[:, None], path, self.path), torch.where(active, var, self.var)
        self.path, self.var = path, var
        return self.path, self.var

    def read(self, t, xq, TH=None, budget=None, Fm=None):
        """Recall: the world's read for frame t [B], drawn at code xq [B, PH] (read_core). Fm: the frames written so far,
        from the host (no device sync); the read works on them padded to the next power of two, so its shapes take few
        values (11-25, for compilation). Returns the features [B, 63, KC_, FEAT] and each drawn cell's best candidate
        (frame, cell, ok); all candidates stay in last_read."""
        TH = self.TH if TH is None else TH
        tab = tables(self.p)
        self.last_read = None
        Fm = int(Fm if Fm is not None else self.frame if self.frame is not None else t.max())
        if Fm == 0 or not len(tab["cells"]):
            return torch.zeros(self.B, MAP, KC_, FEAT, device=DEV), None
        Fb = min(self.C, 1 << (Fm - 1).bit_length())                     # the bucket
        args = (TH[:, :Fb], self.wm[:, :Fb], self.vkey[:, :Fb], self.tok[:, :Fb], self.unc[:, :Fb], self.light[:, :Fb],
                self.win[:, :Fb], self.g[:, :Fb], self.dream[:, :Fb], self.psi, self.wp, tab["cells"], tab["world"][:MAP],
                t, xq, self.unc[torch.arange(self.B, device=DEV), (t - 1).clamp(min=0)], WIDTH, self.C, *(budget or BUDGET))
        if self.graphs and TH is self.TH:
            out, f_, c_, ok = self.replay((Fb, budget, id(tab["cells"])), args)
        else:
            out, f_, c_, ok = READ(*args)
        self.last_read = (f_, c_, ok)
        return out, (f_[..., 0], c_[..., 0], ok[..., 0])

    def replay(self, key, args):
        """read_core as a CUDA graph for this bucket, captured on first use. The store slices are views of this memory's
        arrays, which are only ever changed in place; t, xq and the uncertainty are copied into the graph's inputs. The
        outputs are the graph's own and are overwritten by the next replay."""
        if key not in self._graphs:
            static = list(args)
            for i in (13, 14, 15):
                static[i] = args[i].clone()
            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                for _ in range(2):
                    read_core(*static)
            torch.cuda.current_stream().wait_stream(side)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, pool=self._pool):
                out = read_core(*static)
            self._graphs[key] = (graph, static, out)
        graph, static, out = self._graphs[key]
        for i in (13, 14, 15):
            static[i].copy_(args[i])
        graph.replay()
        return out

    def write(self, t, p, v, g, fix, x, var, active):
        """Remember: frame t [B] (lanes in active) at code x, with its code's uncertainty (the root of var)."""
        tab = tables(self.p)
        self.put(self.TH, t, x, active); self.put(self.unc, t, var.clamp(min=0).sqrt(), active)
        self.put(self.wm, t, tab["world"].expand(self.B, -1), active)
        self.put(self.vkey, t, self.p["key"](p[:, tab["cells"]], v), active)
        self.put(self.tok, t, p, active); self.put(self.light, t, v, active); self.put(self.g, t, g, active)
        self.put(self.win, t, M.window(fix), active)
        self.n = torch.where(active, torch.maximum(self.n, t + 1), self.n)


def run_lanes(parts, eps, masks=None, hook=None, post_hook=None):
    """Episodes as lanes, stepped together. eps: dicts with p, v, g, fix, prev_action [T + 1, ...] and pos (the motion
    sensor). masks: per episode, True where the sense is withheld (None: always sensed). hook(mem, t, x, active) before
    each write (the reading's features); post_hook(mem, t, active) after. Returns the memory and the predicted codes."""
    B = len(eps); T = [len(e["p"]) - 1 for e in eps]; C = max(T) + 1
    mem = PlaceMemory(parts, B, C)
    pad = lambda k, shape, dt: torch.stack([torch.cat([torch.as_tensor(e[k]).to(DEV).to(dt), torch.zeros((C - len(e[k]),) + shape, device=DEV, dtype=dt)]) for e in eps])
    P = pad("p", (NCELL, 16), torch.float32); V = pad("v", (8,), torch.float32); G = pad("g", (9, 64), torch.float32)
    FX = pad("fix", (2,), torch.long); A = pad("prev_action", (), torch.long)
    pos = torch.stack([torch.cat([torch.as_tensor(e["pos"], dtype=torch.float32), torch.zeros(C - len(e["pos"]), 2)]) for e in eps]).to(DEV)
    d = torch.cat([torch.zeros(B, 1, 2, device=DEV), pos[:, 1:] - pos[:, :-1]], 1)
    Wm = None
    if masks is not None:
        Wm = torch.zeros(B, C, dtype=torch.bool, device=DEV)
        for b, m in enumerate(masks):
            if m is not None:
                Wm[b, :len(m)] = torch.as_tensor(m, device=DEV)
    xpre = torch.zeros(B, C, PH, device=DEV)
    Tt = torch.tensor(T, device=DEV)
    with torch.no_grad():
        for t in range(C):
            tt = torch.full((B,), t, device=DEV, dtype=torch.long)
            active = tt <= Tt
            mem.frame = t
            x, var = mem.predict(tt, A[:, t], d[:, t], None if Wm is None else ~Wm[:, t])
            xpre[:, t] = x
            if hook is not None:
                hook(mem, tt, x, active)
            mem.write(tt, P[:, t], V[:, t], G[:, t], FX[:, t], x, var, active)
            if post_hook is not None:
                post_hook(mem, tt, active)
    return mem, xpre


# ---------------------------------------------------------------- stage A, saving, loading

def save(parts, path=None):
    RUN.mkdir(parents=True, exist_ok=True)
    torch.save({k: parts[k].state_dict() for k in ("motion", "code", "key")} | {"calib": parts["calib"].state(), "stats": parts.get("stats")},
               path or RUN / "place.pt")


def load(path=None):
    """The place memory's parts, and the tolerance set from their camera code."""
    st = torch.load(path or os.environ.get("PLACE_PARTS") or RUN / "place.pt", map_location=DEV, weights_only=False)
    parts = {"calib": Calibration(), "code": Code().to(DEV), "key": ViewKey().to(DEV),
             "motion": Motion(st["motion"]["protos"], st["motion"]["scale"]).to(DEV)}
    parts["calib"].load(st["calib"])
    for k in ("motion", "code", "key"):
        parts[k].load_state_dict(st[k]); parts[k].eval().requires_grad_(False)
    set_scale(parts["code"], parts["calib"])
    parts["stats"] = st.get("stats")
    return parts


def stage_a(smoke=False):
    """Stage A: the location code (TRAIN 0-199), its tolerance, the motion model (three restarts on TRAIN 0-169, chosen
    on 170-199), the view key (TRAIN 0-199). The camera calibration is the first stage A's."""
    t0 = time.time()
    data = train_data()
    tr = data[:8] if smoke else data[:200]
    first = torch.load(FIRST, map_location=DEV, weights_only=False)
    parts = {"calib": Calibration()}
    parts["calib"].load(first["calib"])
    if smoke:
        CFG["code"]["steps"], CFG["view_key"]["steps"], CFG["motion"]["passes"], CFG["motion"]["restarts"] = 20, 20, 1, [0]
    parts["code"] = train_code(tr, parts["calib"], first["code"]["W"])
    spacing = set_scale(parts["code"], parts["calib"])
    print("code", json.dumps({"spacing": spacing, "width": WIDTH, "smoke": smoke_code(parts["code"])}), flush=True)
    parts["motion"], motion_stats = motion_restarts(data[:6] if smoke else data[:170], data[6:8] if smoke else data[170:200])
    parts["key"] = train_view_key(tr, parts)
    parts["stats"] = {"motion": motion_stats, "spacing": spacing, "seconds": time.time() - t0}
    save(parts, RUN / "place_smoke.pt" if smoke else None)
    print("stage A saved", json.dumps(parts["stats"], default=float), flush=True)


# ---------------------------------------------------------------- gates

def read_reach(parts, eps):
    """Coverage: on revisit cells (map cells entering the view whose world place was seen in an earlier frame), whether
    any of the read's candidates for that drawn cell shows the same world place (true positions and screen layout,
    scoring only), and the read's occupied slots there."""
    K = torch.stack([LM.KR[:MAP].float(), LM.KC[:MAP].float()], -1).to(DEV)
    Kn = K.cpu().numpy().astype(np.int64)
    world = parts["calib"].world[:MAP].cpu().numpy().astype(bool)
    hits = slots = n = 0
    order = sorted(range(len(eps)), key=lambda i: eps[i]["T"])
    for g0 in range(0, len(order), LANES):
        grp = [eps[i] for i in order[g0:g0 + LANES]]
        B, C = len(grp), max(e["T"] for e in grp) + 1
        XT = torch.zeros(B, C, 2, device=DEV)
        for b, e in enumerate(grp):
            XT[b, :e["T"] + 1] = torch.cumsum(sensed(e), 0).to(DEV)
        XTn = XT.round().long().cpu().numpy()
        seen = [set() for _ in range(B)]
        bi = torch.arange(B, device=DEV)

        def hook(mem, tt, x, active):
            nonlocal hits, slots, n
            t = int(tt[0])
            if t == 0:
                return
            rev = np.zeros((B, MAP), bool); ac = active.cpu().numpy()
            for b in range(B):
                if not ac[b]:
                    continue
                now = XTn[b, t] + Kn; prev = {tuple(v) for v in XTn[b, t - 1] + Kn}
                for c in range(MAP):
                    pc = tuple(now[c])
                    rev[b, c] = world[c] and pc not in prev and pc in seen[b]
            if not rev.any():
                return
            n += int(rev.sum())
            rv = torch.as_tensor(rev, device=DEV)
            mem.read(tt, x)
            fr, ce, ok = mem.last_read
            pe = XT[bi[:, None, None], fr] + K[ce.clamp(max=MAP - 1)]
            pq = XT[:, t][:, None, None] + K[None, :, None]
            hit = (((pe - pq).abs().amax(-1) < 0.5) & ok).any(-1)
            hits += int((hit & rv).sum()); slots += int((ok.sum(-1) * rv).sum())

        def post(mem, tt, active):
            t = int(tt[0]); ac = active.cpu().numpy()
            for b in range(B):
                if ac[b]:
                    seen[b].update(tuple(v) for v in XTn[b, t] + Kn)
        run_lanes(parts, grp, hook=hook, post_hook=post)
        torch.cuda.empty_cache()
    return {"cells": n, "coverage": hits / n if n else None, "slots": slots / n if n else None}


def motion_real(mot, eps):
    """The motion model on real inputs, Codex's measures (the parity check's): one step right on movement commands with
    more than one sensed outcome and on blocked ones, and the position within tolerance after 16 steps (overlapping
    windows), sampled."""
    gen = torch.Generator(device=DEV).manual_seed(1332)
    er_all, vr_all, mv_all, bl_all = [], [], [], []
    for e in eps:
        p, v, a, d = (torch.as_tensor(x).to(DEV) for x in (e["p"][:-1].float(), e["v"][:-1].float(), e["prev_action"][1:].long(), sensed(e)[1:]))
        with torch.no_grad():
            x = mot.sample(p, v, a, gen)
        dif = x - d
        w = torch.cat((torch.zeros_like(dif[:1]), dif.cumsum(0)), 0)
        er_all.append(dif.abs().amax(-1).cpu()); vr_all.append((w[16:] - w[:-16]).abs().amax(-1).cpu())
        mv = (a >= 1) & (a <= 4); mv_all.append(mv.cpu()); bl_all.append((mv & (d.abs().sum(-1) == 0)).cpu())
    er, vr, mv, bl = torch.cat(er_all), torch.cat(vr_all), torch.cat(mv_all), torch.cat(bl_all)
    return {"one_step_move": float((er[mv] < WIDTH).float().mean()), "one_step_blocked": float((er[bl] < WIDTH).float().mean()),
            "pose16": float((vr < WIDTH).float().mean())}


def gates(smoke=False):
    """The gates (PLAN): 1. the code's own consistency; 2. with the sense, the right place is among the read's candidates
    on at least 0.95 of revisit cells (held-out TRAIN 270-279 and 12 panel episodes); 3. the motion model on the 120 DEV
    panel episodes' real inputs reproduces the parity-checked recipe: sampled movement and blocked steps right within 1.0
    point of 97.4% and 97.5%, the 16-step position within 2.0 points of 87.0%."""
    t0 = time.time()
    parts = load(RUN / "place_smoke.pt" if smoke else None)
    data = train_data()
    panel = torch.load(LM.DATA / "tokens_panel.pt")
    res = {"code": smoke_code(parts["code"]), "calibration": parts["calib"].score(), "spacing": CELL, "width": WIDTH, "stage_a": parts["stats"]}
    res["reach"] = read_reach(parts, (data[270:271] + panel[:1]) if smoke else (data[270:280] + panel[:12]))
    res["motion_real"] = motion_real(parts["motion"], panel[:4] if smoke else panel[:120])
    mr = res["motion_real"]
    res["gates"] = {"1_code": res["code"]["pass"], "2_coverage": (res["reach"]["coverage"] or 0) >= 0.95,
                    "3_motion": mr["one_step_move"] >= 0.964 and mr["one_step_blocked"] >= 0.965 and mr["pose16"] >= 0.85}
    res["seconds"] = time.time() - t0
    (HERE / ("gates_smoke.json" if smoke else "gates.json")).write_text(json.dumps(res, indent=1, default=float) + "\n")
    print(json.dumps(res, indent=1, default=float), flush=True)


def profile(n=16, frames=400):
    """Milliseconds per batched step of the memory (move, recall, remember) for n lanes of panel episodes, the sense
    present, against P1's budget for the component."""
    parts = load()
    eps = []
    for r in torch.load(LM.DATA / "tokens_panel.pt")[:n]:
        T = min(r["T"], frames)
        eps.append({k: (x[:T + 1] if torch.is_tensor(x) and len(x) == r["T"] + 1 else x) for k, x in r.items()} | {"T": T})
    hook = lambda mem, tt, x, active: mem.read(tt, x)
    run_lanes(parts, eps[:2], hook=hook)
    steps = max(e["T"] for e in eps) + 1
    torch.cuda.synchronize(); t0 = time.time()
    run_lanes(parts, eps, hook=hook)
    torch.cuda.synchronize(); dt = time.time() - t0
    res = {"lanes": n, "steps": steps, "ms_per_batched_step": 1000 * dt / steps, "ms_per_frame_stream": 1000 * dt / steps / n}
    print(json.dumps(res, indent=1))
    (HERE / "profile.json").write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    a = sys.argv
    {"smoke": lambda: (stage_a(smoke=True), gates(smoke=True)), "stage_a": lambda: stage_a(), "gates": lambda: gates(),
     "profile": lambda: profile()}[a[1]]()
