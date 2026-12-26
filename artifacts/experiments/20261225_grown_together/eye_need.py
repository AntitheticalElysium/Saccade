"""Does memory know what a look is worth? Before the eye is given a question, the need is counted (EYE_AND_MEMORY.md, principle 8): twice in December it asked memory and gained nothing.
Nothing is trained but a small ridge regression.

    ./run.sh craftax|maze eye_need.py score      # -> OUT/eye-WORLD.pt: at some 500 moments of the monitor worlds, half of them before a reward, what each of the 49 looks is worth to
                                                 #    the finished agent, by its eye's own teacher (../20261222_maze_3d/eye_test.py, twice under independent noise); what its eye
                                                 #    predicts for each; and what memory says of the nine spots each look would cover
    ./run.sh craftax|maze eye_need.py table      # -> eye_need.txt

What memory says of a spot, asked "this spot, in this light, lately" (the world's question of the second panel): how strong the match is, how much what comes back disagrees, how far it
is from what is seen now, whether the spot was ever seen, how long ago, whether it was ever looked at closely, how long ago.
"""
import sys

import numpy as np
import torch

import askers as A
import gather as G
from fields import OUT

DEV = torch.device("cuda")
SIGNALS = ("strength", "disagreement", "mismatch", "seen", "how long ago", "looked at", "how long ago looked at", "not the world")
WARM, START, EACH = 48, {"craftax": 500, "maze": 250}, {"craftax": 8, "maze": 10}


def places(world, pasts, rng):
    """(world, its moment) of the looks scored: half where a reward comes next, half anywhere, late enough for memory to hold something and a life to have begun."""
    out = []
    for n, x in enumerate(pasts):
        T, end = len(x["gain"]), x["end"].numpy()
        life = np.r_[0, np.flatnonzero(np.diff(end)) + 1]                # where each life begins
        since = np.arange(T) - life[np.searchsorted(life, np.arange(T), side="right") - 1]
        ok = (np.arange(T) >= START[world]) & (since >= WARM) & (np.arange(T) < end)
        paid = np.r_[x["gain"].numpy()[1:] != 0, False] & ok
        a = rng.permutation(np.flatnonzero(paid))[:EACH[world] // 2]
        b = rng.permutation(np.flatnonzero(ok))[:EACH[world] - len(a)]
        out += [(n, int(s), int(s - since[s]), bool(paid[s])) for s in np.r_[a, b]]
    return out


@torch.no_grad()
def worth(world, sites, eps, lives, seed=0):
    """What each look at those moments is worth [sites, 4, 49, 2], and what the released eye predicts [sites, 49, 2]: outcome, then visual. The looks before are drawn at random."""
    from saccade import data as D, gaze_credit as GC, gaze_rollout as GR, model as M, train as TR
    m, ck = G.network({"craftax": "artifacts/saccade_ap15/p1_world1/ckpt_10.pt", "maze": "artifacts/saccade_ap1_maze/p1_world1/ckpt_10.pt"}[world], "trained")
    cfg, den, e = ck["cfg"], m.denoiser, ck["fixation_controller"]
    r, tc = cfg["fixation"]["predictive_eye"], cfg["shortcut"]["context_signal"]
    head = GR.LookHead(2 * den.W, r["hidden"]).to(DEV).eval().requires_grad_(False)
    head.load_state_dict(e["published"])
    eye = GR.Rollout(m, head, e["mean"].to(DEV), e["std"].to(DEV), None, None, r["record_tile"], True)
    n, L, t, tau, code = 16, WARM + 2, WARM, tc / den.k_max, M.shortcut_code(tc, den.k_max.bit_length() - 1, den.k_max)
    keys, out, said = [k for k in ("reward", "terminated", "action", "felt")], [], []
    lengths = [[eps[i].T + 1 for i in w] for w in lives]
    for b in range(0, len(sites), n):
        batch = sites[b:b + n]
        batch = batch + batch[:n - len(batch)]                           # (a full batch; the copies are dropped)
        look, recs = D.fixation_prior(np.random.default_rng(seed + b), (n, L)), []
        for j, (w, s, begin, _) in enumerate(batch):                     # the life in which moment s falls, and its place there
            life = int(np.searchsorted(np.cumsum(lengths[w]), s, side="right"))
            assert begin == sum(lengths[w][:life])
            recs.append([(lives[w][life], j + 1, u, *xy) for u, xy in zip(range(s - begin - WARM, s - begin + 2), look[j])])
        d = {k: torch.as_tensor(v, device=DEV) for k, v in D.gather(eps, recs, cfg["memory"].get("sensor")).items()}
        d["first"][:, 0] = True
        gen, past = torch.Generator(DEV).manual_seed(seed + b), slice(t - 8, t)
        with TR.autocast(DEV, cfg):
            p, v = m.perception.periphery(d["frames"])
            g = torch.cat([m.perception.sharp(M.crop(d["frames"][:, a:a + 16], d["fixation"][:, a:a + 16]).flatten(0, 1)).unflatten(0, (n, -1)) for a in range(0, L, 16)], 1)
            reads, rs = m.record.scan(p, d["first"], m.record.zero(n, DEV))
            x = m.belief.tokens(m.belief.percept_embed(M.Percept(p, g, v, d["fixation"]), rs), *(d[k] for k in keys if k in d))
            y, carry = m.belief(x[:, :2 * t], m.belief.initial(n, DEV))
            before = torch.cat([torch.zeros_like(y[:, :1]), y[:, 1::2]], 1).float()
            noise = [tau * q + (1 - tau) * torch.randn(q.shape, device=DEV, generator=gen) for q in (p, g, v)]
            cache = GC.prefix_cache(den, tuple(q[:, past] for q in noise), torch.full_like(d["prev_action"][:, past], code), d["prev_action"][:, past],
                                    (m.belief.memory(before[:, past]), reads[:, past]), d["fixation"][:, past], d["position"][:, past])
            idx, every = torch.arange(n, device=DEV), torch.arange(49, device=DEV).expand(n, -1)
            blank = (1 - tau) * torch.randn(g[:, t:t + 1].shape, device=DEV, generator=gen)
            now = (noise[0][:, t:t + 1], blank, noise[2][:, t:t + 1]), (m.belief.memory(before[:, t:t + 1]), reads[:, t:t + 1])
            got = []
            for probe in torch.randint(49, (2, n), device=DEV, generator=gen):
                for s in (seed + b + 1, seed + b + 100003):
                    got.append(torch.cat([GC.scores(m, cfg, M.Percept(p, g, v, d["fixation"]), d, reads, rs, idx, torch.full_like(idx, t), w, probe, s, *now, cache, carry) for w in every.split(7, 1)], 1))
            at = slice(t, t + 1)
            base = GR.physical_base(den, noise[0][:, at], noise[2][:, at], reads[:, at], torch.full_like(d["prev_action"][:, at], code), d["prev_action"][:, at])
            base = tuple(z.transpose(0, 1).contiguous().unsqueeze(2)[0] for z in base)
            a = den.time_angles(d["position"].new_zeros((), dtype=torch.float), d["position"][:, at]).unsqueeze(-3)
            feature = GR.take_windows(GR.current_tokens(den, base, m.belief.memory(before[:, at]), eye.rotary, (a.cos(), a.sin())), eye.windows)
        said.append(head((feature.float() - eye.mean) / eye.std).float().cpu())
        out.append(torch.stack(got, 1).float().cpu())
        print(b + n, len(sites), flush=True)
    return torch.cat(out)[:len(sites)], torch.cat(said)[:len(sites)], M.WINDOWS.cpu()


@torch.no_grad()
def memory(world, sites, pasts, looks, windows):
    """What memory says of each window's nine spots at each site [sites, 49, signals]."""
    tools, out = A.Tools(world, pasts), torch.zeros(len(sites), 49, len(SIGNALS))
    w = torch.load(A.OUT / f"weights-{world}.pt")["best"]["look", "both"]
    for n in sorted({s[0] for s in sites}):
        mine = [i for i, s in enumerate(sites) if s[0] == n]
        p, t = A.Past(pasts[n], tools, world), torch.tensor([sites[i][1] for i in mine], device=DEV)
        q, j = torch.arange(len(t), device=DEV).repeat_interleave(p.N), torch.arange(p.N, device=DEV).repeat(len(t))
        now, past = t[q], p.t < t[q][:, None] - A.WINDOW
        like = [A.near(p.spot[now, j], p.spot.flatten(0, 1)).view(len(q), p.T, p.N), (A.near(p.here[now], p.here) * A.facing(p.heading[now], p.heading))[..., None],
                (p.light[now] @ p.light.T)[..., None], -(now[:, None] - p.t).clamp(min=1).float().log()[..., None]]
        share, strength = A.recall(like, w, past[..., None] & p.real)
        codes = p.code.flatten(0, 1)
        guess = share @ codes
        spread, off = share @ codes.square().sum(1) - guess.square().sum(1), (guess - p.code[now, j]).square().sum(1)
        where = p.views(t)[q, :, j]                                      # [n, T]: which cell showed this spot at each earlier moment (-1: none)
        old = (where >= 0) & past
        fix = looks[n].to(DEV)                                           # the look at each moment (row, column)
        covered = old & ((where // 9 - fix[:, 0]).abs() <= 1) & ((where % 9 - fix[:, 1]).abs() <= 1)
        ago = lambda z: torch.where(z.any(1), (now - ((z * (p.t + 1)).amax(1) - 1)).float(), torch.tensor(4096., device=DEV)).log()
        cells = torch.zeros(len(t), 81, len(SIGNALS), device=DEV)
        cells[:, :p.N, :7] = torch.stack([strength, spread, off, old.any(1).float(), ago(old), covered.any(1).float(), ago(covered)], -1).view(len(t), p.N, 7)
        cells[:, p.N:, 7] = 1
        out[mine] = cells[:, windows.to(DEV)].mean(2).cpu()
    return out


def score(world):
    from saccade import data as D
    pasts, rng = G.load(world, "trained", "monitor"), np.random.default_rng(0)
    path = {"craftax": "artifacts/saccade_ap15/p1_world1/ckpt_10.pt", "maze": "artifacts/saccade_ap1_maze/p1_world1/ckpt_10.pt"}[world]
    eps = D.load_split(torch.load(G.ROOT / path, weights_only=False, map_location="cpu", mmap=True)["cfg"])["monitor"]
    eps = [e for e in eps if world == "maze" or e.store.endswith("persistent_v1")]
    lives = D.worlds(eps) if world == "craftax" else [[i] for i in range(len(eps))]
    sites = places(world, pasts, rng)
    scores, said, windows = worth(world, sites, eps, lives)
    torch.cuda.empty_cache()
    signals = memory(world, sites, pasts, torch.load(G.OUT / f"looks-{world}-monitor.pt"), windows)
    torch.save(dict(sites=sites, scores=scores, said=said, signals=signals), OUT / f"eye-{world}.pt")


def table(world):
    """How much of what makes one look better than another at the same moment is foretold: by the eye, by memory, by both. Fitted on half of the worlds, read on the other half, both ways."""
    z = torch.load(OUT / f"eye-{world}.pt")
    of, paid = np.array([s[0] for s in z["sites"]]), np.array([s[3] for s in z["sites"]])
    inside = lambda a: a - a.mean(1, keepdims=True)
    s = z["scores"].double().numpy()
    truth = {"outcome": inside(s[:, 0, :, 0]), "visual": inside(s[:, :, :, 1].mean(1))}
    ceiling = {"outcome": 1., "visual": None}
    a, b = inside(s[:, [0, 2], :, 1].mean(1)), inside(s[:, [1, 3], :, 1].mean(1))
    r = (a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum())
    ceiling["visual"] = 2 * r / (1 + r)                                  # what a perfect reader of the look's worth would explain of the mean of the two noises
    said, sig = z["said"].double().numpy(), z["signals"].double().numpy()
    sets = {"the eye": said, "memory": sig, "both": np.concatenate([said, sig], 2),
            "both, and how they combine": np.concatenate([said, sig, sig ** 2, *(said[..., i:i + 1] * sig for i in range(2))], 2)}
    print(f"\n{world}: {len(of)} moments of {len(set(of))} worlds, {paid.sum()} before a reward. Share of the differences between looks that is foretold (1: all; the most there is: outcome "
          f"unknown, visual {ceiling['visual']:.2f}), and what the look so chosen brings over an average look (nats; the best look)")
    dice = np.random.default_rng(0).integers(len(set(of)), size=(2000, len(set(of))))
    ids = np.array(sorted(set(of)))
    for k, y in truth.items():
        best, rows = y.max(1), {}
        for name, x in sets.items():
            x, guess = inside(x), np.zeros_like(y)
            x = x / x.std((0, 1)).clip(1e-9)
            for fold in (0, 1):
                fit = of % 2 == fold
                X, Y = x[fit].reshape(-1, x.shape[2]), y[fit].reshape(-1)
                w = np.linalg.solve(X.T @ X + .01 * len(X) * np.eye(X.shape[1]), X.T @ Y)
                guess[~fit] = x[~fit] @ w
            rows[name] = guess
        won = {n: np.take_along_axis(y, g.argmax(1)[:, None], 1)[:, 0] for n, g in rows.items()}
        part = {n: ((y ** 2).sum(1) - ((y - g) ** 2).sum(1), (y ** 2).sum(1)) for n, g in rows.items()}
        by = lambda v: np.array([v[of == i].sum() for i in ids])
        count = by(np.ones(len(of)))
        ci = lambda v: f"{v[0]:+.3f} [{np.percentile(v[1:], 2.5):+.3f}, {np.percentile(v[1:], 97.5):+.3f}]"
        ratio = lambda a, c: np.r_[a.sum() / c.sum(), a[dice].sum(1) / c[dice].sum(1)]
        R = {n: ratio(by(p[0]), by(p[1])) for n, p in part.items()}
        W = {n: ratio(by(v), count) for n, v in won.items()}
        for n in rows:
            print(f"  {k:8s}{n:28s} foretold {ci(R[n])}   brings {ci(W[n])}" + ("" if n == "the eye" else f"   more than the eye: foretold {ci(R[n] - R['the eye'])}, brings {ci(W[n] - W['the eye'])}"))
        print(f"  {k:8s}{'the best look there is':28s} {'':34s}brings {ci(ratio(by(best), count))}")
        r = [np.corrcoef(inside(sig)[..., i].ravel(), y.ravel())[0, 1] for i in range(len(SIGNALS))]
        print("           each signal alone: " + ", ".join(f"{n} {c:+.2f}" for n, c in zip(SIGNALS, r)))


if __name__ == "__main__":
    {"score": score, "table": table}[sys.argv[2]](sys.argv[1])
