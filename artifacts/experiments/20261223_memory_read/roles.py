"""Which job does surprise have? (PLAN.md, fourth part)      python roles.py        # CPU, from the repository root; needs rate.py states -> roles.json"""
import json, math, os, sys, time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

sys.path[:0] = [os.getcwd(), "artifacts/experiments/20261223_writer_credit"]
from saccade import data as D, model as M, train as T
from saccade.eval import memory as E

HERE, OUT, LEN, W = Path(__file__).parent, Path.home() / ".cache/saccade_runs/20261223_writer_credit", 2512, 256
LATE, LAG = 1264, 5
torch.set_num_threads(5)
say = lambda q: f"{q[0]:+.2f} [{q[1]:+.2f}, {q[2]:+.2f}]"


def worlds():
    """The run's persistent worlds, whole: per action, the command's state, the percept's state it led to, its reward."""
    X, rows, out = np.load(OUT / "rate-x.npy", mmap_mode="r"), np.load(OUT / "rate-rows.npz"), []
    for s in range(1, 16, 2):
        z = torch.from_numpy(np.array(X[:, s, :, :2])).flatten(0, 1)
        first, fresh, r = (torch.from_numpy(rows[k][:, s, -256:]).flatten() for k in ("first", "fresh", "reward"))
        cut = fresh.nonzero()[:, 0].tolist()
        for a, b in zip(cut, cut[1:]):
            keep = (~first[a:b]).nonzero()[:, 0][:LEN] + a
            if len(keep) == LEN:
                out.append((z[keep - 1, 1], z[keep, 0], r[keep]))
    return [torch.stack(v) for v in zip(*out)]


def held():
    out = []
    for w in torch.load(OUT / "rate-monitor.pt"):
        if w["world"]:
            keep = (~w["first"][0]).nonzero()[:, 0][:LEN]
            out.append((w["x"][0, 2 * (keep - 1) + 1], w["x"][0, 2 * keep], w["reward"][0][keep]))
    return [torch.stack(v) for v in zip(*out)]


def main():
    torch.manual_seed(0)
    tic, cfg = time.time(), yaml.safe_load(open("saccade/m0.yaml"))
    o = M.Outcome(cfg)
    train, test = worlds(), held()
    n, H = len(train[0]), len(test[0])
    print("worlds", n, "held", H, round(time.time() - tic), flush=True)

    # ---- before any memory: what the next step brings, from the command's state ----
    trunk = nn.Sequential(nn.LayerNorm(W), nn.Linear(W, W), nn.SiLU())
    state, reward = nn.Linear(W, W), nn.Linear(W, 256)
    opt = torch.optim.AdamW([*trunk.parameters(), *state.parameters(), *reward.parameters()], lr=1e-3)
    unit = train[1][:64].float().std((0, 1))
    for _ in range(2500):
        i, t = torch.randint(n, (2048,)), torch.randint(LEN, (2048,))
        q, p, r = (v[i, t].float() for v in train)
        h = trunk(q)
        loss = ((state(h) - p) / unit).square().mean() + F.cross_entropy(reward(h), o.bin_of(r))
        opt.zero_grad(), loss.backward(), opt.step()
    print("one-step predictor", round(float(loss), 3), round(time.time() - tic), flush=True)

    @torch.no_grad()
    def stored(q, p, r):
        """One world's steps -> the outcome's surprise (a gradient on the command's state), the next state's surprise, the state, how surprising the outcome was."""
        with torch.enable_grad():
            c = q.float().requires_grad_()
            h = trunk(c)
            ce = F.cross_entropy(reward(h), o.bin_of(r), reduction="none")
            s, = torch.autograd.grad(ce.sum(), c)
        return s, p.float() - state(h.detach()), F.layer_norm(p.float(), (W,)), ce.detach()
    some = [torch.cat(v) for v in zip(*(stored(*(v[j] for v in train)) for j in range(0, n, 25)))]
    (ms, ss), (mu, su) = ((v.mean(0), v.std(0).clamp_min(1e-3 * v.std())) for v in some[:2])

    @torch.no_grad()
    def reads(q, p, r, at):
        """What each job hands the reader at steps `at` of one world: everything from steps at least LAG before."""
        s, u, x, ce = stored(q, p, r)
        s = (s - ms) / ss
        k = at - LAG                                                     # as the running model: the read before outcome `at` holds rows five frames old
        total = lambda v: torch.cat([torch.zeros(1, v.shape[1], dtype=torch.float64), v.double().cumsum(0)])[k].float()
        nk = k[:, None].float()
        past = torch.arange(LEN)[None] < k[:, None]

        def near(a, b, beta, c):
            """Cosine similarity after taking away each question's own centre c [steps, W]."""
            bc, cc, ac = c @ b.T, c.square().sum(1, keepdim=True), (a * c).sum(1, keepdim=True)
            dot = a @ b.T - bc - ac + cc
            size = (a.square().sum(1, keepdim=True) - 2 * ac + cc).sqrt() * (b.square().sum(1) - 2 * bc + cc).clamp_min(1e-9).sqrt()
            return torch.exp(beta * (dot / size.clamp_min(1e-9) - 1)) * past
        kq = near(q[at].float(), q.float(), 10., total(q.float()) / nk)  # the present command's situation against every past one, centred on what is past (Codex:
                                                                         # the first version centred on the whole world, future included)
        ks = near(s[at - 1], s, 10., torch.zeros(len(at), W)) * (torch.arange(LEN)[None] < k[:, None] - 1)                                     # the last outcome's surprise against every past one, and what came after
        after = torch.cat([x[1:], x[-1:]]), torch.cat([s[1:], s[-1:]])
        wide = lambda K, v: K @ v / K.sum(1, keepdim=True).clamp_min(1e-9)
        score = lambda K, v: K @ v / K.square().sum(1, keepdim=True).sqrt().clamp_min(1e-9)
        total_s = total(s) / nk.sqrt()
        return {"content: the sum of surprises": total_s, "the state's average": total(x) / nk, "gate: the state, by how surprising": total(x * ce[:, None]) / total(ce[:, None]),
                "record: state and surprise": torch.cat([total_s, total(x) / nk], 1), "cue: what followed similar surprises": torch.cat([wide(ks, after[0]), score(ks, after[1])], 1),
                "bound: surprises in situations like this": score(kq, s), "bound: states that followed situations like this": wide(kq, x),
                "content and bound surprises": torch.cat([total_s, score(kq, s)], 1)}

    def table(d, steps):
        rows = {}
        for j in range(len(d[0])):
            at = steps(j)
            z = reads(*(v[j] for v in d), at)
            z |= {"q": d[0][j][at].float(), "y": o.bin_of(d[2][j][at])}
            for k, v in z.items():
                rows.setdefault(k, []).append(v)
        return {k: torch.stack(v) for k, v in rows.items()}
    gen = torch.Generator().manual_seed(1)
    fit_on, judged = table(train, lambda j: LATE + torch.randperm(LEN - LATE, generator=gen)[:96]), table(test, lambda j: torch.arange(LATE, LEN, 4))
    names = [k for k in fit_on if k not in ("q", "y")]
    print("read", round(time.time() - tic), flush=True)

    def fit(name, seed):
        torch.manual_seed(seed)
        flat = lambda d, k: d[k].flatten(0, 1)
        q, y = flat(fit_on, "q"), flat(fit_on, "y")
        with torch.no_grad():
            base = reward(trunk(q))
        if name:
            e = flat(fit_on, name)
            m, s = e.mean(0), e.std(0).clamp_min(1e-6)
            e = (e - m) / s
        now, past, out = nn.Linear(W, 64), nn.Linear(e.shape[1] if name else 1, 64, bias=False), nn.Linear(64, 256)
        nn.init.zeros_(out.weight), nn.init.zeros_(out.bias)
        opt = torch.optim.AdamW([*now.parameters(), *past.parameters(), *out.parameters()], lr=1e-3, weight_decay=0.01)
        turns, size = 6 * len(q) // 1024, 1024
        for t in range(turns):
            for g in opt.param_groups:
                g["lr"] = 1e-3 * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * t / turns)))
            i = torch.randint(len(q), (size,))
            loss = F.cross_entropy(base[i] + out(F.silu(now(q[i]) + (past(e[i]) if name else 0))), y[i])
            opt.zero_grad(), loss.backward(), opt.step()
        with torch.no_grad():
            q, y = judged["q"], judged["y"]
            z = reward(trunk(q)) + out(F.silu(now(q) + (past((judged[name] - m) / s) if name else 0)))
            return F.cross_entropy(z.flatten(0, 1), y.flatten(), reduction="none").view(y.shape).mean(1).numpy()
    draw, res = np.random.default_rng(0).integers(H, size=(4000, H)), {"A": {}, "B": {}}
    none = np.stack([fit(None, s) for s in range(3)])
    print("A. what is this world like: next-reward loss without memory %.5f; saved, thousandths" % none.mean(), flush=True)
    kept = {}
    for name in names:
        kept[name] = np.stack([fit(name, s) for s in range(3)])
        d = 1000 * (none - kept[name])
        res["A"][name] = {"saved": [float(d.mean()), *np.percentile(d.mean(0)[draw].mean(1), [2.5, 97.5]).tolist()], "per fit": d.mean(1).tolist()}
        print(f"   {name:52s} {say(res['A'][name]['saved'])}  per fit {[round(float(v), 1) for v in d.mean(1)]}  {time.time() - tic:.0f} s", flush=True)
    d = 1000 * (kept[names[0]] - kept["content and bound surprises"])
    res["A"]["what binding adds to the sum"] = q = [float(d.mean()), *np.percentile(d.mean(0)[draw].mean(1), [2.5, 97.5]).tolist()]
    print(f"   {'what binding adds to the sum':52s} {say(q)}", flush=True)

    # ---- B. what did I see: one stored moment, by a linear reader ----
    ck = torch.load("artifacts/saccade_ap15/p1_world1/ckpt_10.pt", map_location="cpu", mmap=True, weights_only=False)
    mon = D.load_split(ck["cfg"])["monitor"]
    ids = [w for w in D.worlds(mon) if mon[w[0]].world]
    things, rng = {"water": 3, "tree": 5, "coal": 8, "iron": 9, "crafting table": 11}, np.random.default_rng(0)
    vec, seen, new = {"the state": [], "surprise about the state": [], "surprise about the outcome": [], "surprise about the outcome, its direction": []}, [], []
    for j, w in enumerate(ids):
        L, _ = E.labels([mon[i] for i in w])
        first = np.r_[tuple(np.arange(mon[i].T + 1) == 0 for i in w)]
        keep = np.nonzero(~first)[0][:LEN]
        there = np.stack([(L["view"].reshape(len(first), -1) == v).any(1) for v in things.values()], 1)
        before = np.stack([np.roll(there, k, 0) for k in range(1, 6)])
        s, u, x, _ = stored(*(v[j] for v in test))
        for k, v in zip(vec, (x, u, s, F.normalize(s, dim=-1))):
            vec[k].append(v.numpy())
        seen.append(there[keep]), new.append(np.where(~before.any(0), 1, np.where(before.all(0), 2, 0))[keep])
    seen, new = np.stack(seen), np.stack(new)                            # new: 1 the thing was out of view for the five steps before, 2 in view throughout
    order = rng.permutation(H)
    tr, te = order[:48], order[48:]

    def auc(a, b):
        r = np.concatenate([a, b]).argsort().argsort()
        return (r[:len(a)].mean() - (len(a) - 1) / 2) / len(b)
    print("B. what did I see: how well one stored moment tells it (0.5: chance, 1: always)", flush=True)
    for k, v in vec.items():
        v = np.stack(v)
        m, s = v[tr].mean((0, 1)), v[tr].std((0, 1)) + 1e-6
        a, b = ((v[i] - m).reshape(-1, W) / s for i in (tr, te))
        G = a.T @ a + 1e3 * np.eye(W)
        row = {}
        for t, thing in enumerate(things):
            y = seen[tr][..., t].reshape(-1).astype(float)
            score = b @ np.linalg.solve(G, a.T @ (y - y.mean()))
            here, how = seen[te][..., t].reshape(-1), new[te][..., t].reshape(-1)
            row[thing] = {"just appeared": float(auc(score[here & (how == 1)], score[~here & (how == 1)])), "in view for a while": float(auc(score[here & (how == 2)], score[~here & (how == 1)])), "cases": [int((here & (how == q)).sum()) for q in (1, 2)]}
        res["B"][k] = row
        mean = {c: np.mean([q[c] for q in row.values()]) for c in ("just appeared", "in view for a while")}
        print(f"   {k:42s} just appeared {mean['just appeared']:.2f}   in view for a while {mean['in view for a while']:.2f}   ", {t: (round(q["just appeared"], 2), round(q["in view for a while"], 2)) for t, q in row.items()}, flush=True)
    (HERE / "roles.json").write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
