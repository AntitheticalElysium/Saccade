"""How often should the agent ask "where have I seen this?", and what must the one who judges the answers know? (RESULTS.md, 5.) The agent is untouched: the codes are its own (bowl.py's lives), the walks true, the sensed steps drift (drift.py). Only the judge learns, from the simulator's truth: a stand-in, to read the data with.

    CUDA_VISIBLE_DEVICES= python often.py collect OUT.npz MAZE                           # answers from known places, on mazes that are not read afterwards (1 to 4)
    CUDA_VISIBLE_DEVICES= python often.py learn JUDGES.pt COLLECTED.npz [...]
    CUDA_VISIBLE_DEVICES= python often.py walk OUT.npz JUDGES.pt MAZE ROBOT WAY[,WAY..]  # WAY: a name of WAYS
    CUDA_VISIBLE_DEVICES= python often.py table OUT.npz [...]

When it asks, 40 cells of the view put two questions to 4,096 surfaces seen 65 steps ago or more, drawn anew, from the place it believes in: one near (within 50 cm), one wide (1.5 m). Each answer is the movement, in closed form, that lays the view on what looked like it (find.py). The judge, a small network, shares out one unit of trust between staying
and the two answers. Each moment is filed where the agent then believes itself to be, and never moved.
1. Asking at every step or at one in eight. Claim: each step brings new evidence. Rival: neighbouring steps repeat the same mistake, so asking more often gains nothing, or harms.
2. The judge sees the answers alone (how much of the view found a match, how well it fits, how alike it looks, how far it is), or also how unsure the agent is by now (a doubt that grows with the walk, and becomes what the judge says is left after each answer). Claim: the answers alone say enough, which is all that the gain of one Mamba cell can use.
   Rival: without one's own doubt, the same evidence is counted again and again.
Read: for surfaces in view that it had seen 65 steps ago or more, how far the newest such memory lies from where the agent now looks for it. At 25 cm the error of the next picture has doubled (RESULTS.md, 1).
Changed after trials on mazes 1 to 4: a first version had one wide question and a judge written by hand; it believed what it "recognised" on ground it had never seen, and did worse than never asking."""
import json, sys
from pathlib import Path

import numpy as np

import drift

LIVES = Path.home() / ".cache/saccade_runs/20261227_spatial_belief/lives"
OLD, CELLS, DRAWN, LOOK = 64, 40, 4096, 8.
QUESTIONS = np.geomspace(.5, .25, 3), np.geomspace(1.5, .25, 5)          # how far it looks (metres), round after round: near, wide
SPREAD = .1, .2, .4, .8                                                  # for the judge without a doubt: how far off (metres) it was, on average, while learning; the best on the trial mazes is read
WAYS = {"never": None, **{f"{often}-{judge}": (e, judge) for often, e in (("eighth", 8), ("every", 1)) for judge in (*(f"answers{s}" for s in SPREAD), "doubt")}}
turn = drift.turn


def life(n):
    z = np.load(LIVES / f"maze-{n:02d}.npz")
    g, look = z["geometry"].astype(np.float64), z["look"].astype(np.float32)
    v, x, eye = g[:, :12].reshape(-1, 3, 4), g[:, 12:336].reshape(-1, 81, 4), g[:, 336:339]
    true = np.concatenate([eye[:, :2], np.unwrap(np.arctan2(v[:, 2, 1], v[:, 2, 0]))[:, None]], 1)
    code = (look - look.mean((0, 1))) / (look.std((0, 1)) + 1e-6)
    return true, np.concatenate([turn(x[..., :2] - eye[:, None, :2], -true[:, None, 2]), x[..., 2:3]], -1), x[..., 3] < 25, code / np.linalg.norm(code, axis=-1, keepdims=True)


def lay(rel, pose):
    """What is measured from the camera [.., n, 3], laid out from these places [.., 3]."""
    return np.concatenate([turn(rel[..., :2], pose[..., None, 2]) + pose[..., None, :2], rel[..., 2:]], -1)


def before(true, rel, solid, size):
    """For each cell of each frame: the newest row, older than OLD steps, that showed the same spot (a cube of this size), and in which cell; -1: none."""
    T = len(true)
    spot = np.unique(np.floor(lay(rel, true)[solid] / size).astype(int), axis=0, return_inverse=True)[1].ravel()
    row, cell = np.nonzero(solid)
    order = np.lexsort((row, spot))
    key = spot[order] * (2 * T) + row[order] + T
    i = np.searchsorted(key, spot * (2 * T) + row - OLD + T) - 1
    ok = (i >= 0) & (spot[order][i] == spot)
    out = np.full((2, *solid.shape), -1)
    out[:, row[ok], cell[ok]] = row[order][i[ok]], cell[order][i[ok]]
    return out


def answer(pose, now, like, old, reaches):
    """The place from which the view `now` [n, 3] lies on the surfaces `old` [m, 3] that look like it (like [n, m]), and what this answer says of itself."""
    start, k, miss = pose, 0., 9.
    for r in reaches:
        p = turn(now[:, :2], pose[2]) + pose[:2]
        z = like - ((p[:, :1] - old[:, 0]) ** 2 + (p[:, 1:] - old[:, 1]) ** 2 + (now[:, 2:] - old[:, 2]) ** 2) / (2 * r * r)
        top = np.maximum(z.max(1, keepdims=True), LOOK * .5 - 4.5)       # "nothing": no closer than three reaches at half a likeness
        w = np.exp((z - top).astype(np.float32))
        s = w.sum(1)
        y, c = (w @ old) / np.maximum(s, 1e-9)[:, None], s / (s + np.exp(LOOK * .5 - 4.5 - top[:, 0]))
        if c.sum() < 3:
            return np.zeros(3), np.r_[0., 1., 0., 0., 0., 0., 0.]
        a, b = (c @ now[:, :2]) / c.sum(), (c @ y[:, :2]) / c.sum()
        q, u = now[:, :2] - a, y[:, :2] - b
        angle = np.arctan2((c * (q[:, 0] * u[:, 1] - q[:, 1] * u[:, 0])).sum(), (c * (q * u).sum(1)).sum())
        pose = np.r_[b - turn(a, angle), angle]
        k, miss = c.mean(), np.sqrt((c * ((turn(now[:, :2], angle) + pose[:2] - y[:, :2]) ** 2).sum(1)).sum() / c.sum())
    p = turn(now[:, :2], pose[2]) + pose[:2]
    near = (p[:, :1] - old[:, 0]) ** 2 + (p[:, 1:] - old[:, 1]) ** 2 + (now[:, 2:] - old[:, 2]) ** 2 < .35 ** 2
    best = np.where(near, like / LOOK, 0).max(1)                         # for each surface, the likest one within 35 cm
    e = drift.wrap((pose - start)[None])[0]
    return e, np.r_[k, min(miss, 1.), near.any(1).mean(), best.mean(), (best > .6).mean(), np.log(np.linalg.norm(e[:2]) + .02), np.log(abs(e[2]) + .005)]


def ask(pose, t, seen, filed, row, cell, count, rng):
    """Both questions, from `pose`: how far each answer lies [2, 3], and what they say of themselves [14]."""
    _, rel, solid, code = seen
    i, some = rng.integers(count, size=DRAWN), rng.permutation(np.flatnonzero(solid[t]))[:CELLS]
    like, old = LOOK * code[t, some] @ code[row[i], cell[i]].T, filed[row[i], cell[i]].astype(np.float32)
    got = [answer(pose, rel[t, some].astype(np.float32), like, old, r) for r in QUESTIONS]
    return np.stack([g[0] for g in got]), np.concatenate([g[1] for g in got])


def collect(out, n):
    n = int(n)
    seen = true, rel, solid, _ = life(n)
    at, rng = lay(rel, true), np.random.default_rng([3, n])
    row, cell = np.nonzero(solid)
    upto, rows = np.searchsorted(row, np.arange(len(true) + 1)), []
    for t in range(OLD + 6, len(true)):
        s = np.exp(rng.uniform(np.log(.03), np.log(2.)))                 # how unsure it is (metres), and how far off, drawn from that
        off = np.r_[rng.normal(0, s, 2), rng.normal(0, .15 * s)]
        e, says = ask(true[t] + off, t, seen, at, row, cell, upto[t - OLD], rng)
        rows.append(np.r_[s, -off, e.ravel(), says])
    np.savez_compressed(out, rows=np.array(rows, np.float32))


def judge(doubt):
    import torch
    return torch.nn.Sequential(torch.nn.Linear(14 + doubt, 48), torch.nn.GELU(), torch.nn.Linear(48, 48), torch.nn.GELU(), torch.nn.Linear(48, 5))


def learn(out, *paths):
    import torch
    r = torch.tensor(np.concatenate([np.load(p)["rows"] for p in paths]))
    s, need, e, says = r[:, :1], r[:, 1:4], r[:, 4:10].view(-1, 2, 3), r[:, 10:]
    unit, mean, std, got = torch.tensor([1., 1., .15]), says.mean(0), says.std(0) + 1e-3, dict()
    for name in (*(f"answers{q}" for q in SPREAD), "doubt"):
        torch.manual_seed(0)
        own = name == "doubt"
        net = judge(own)
        weight = torch.ones(len(r)) if own else torch.exp(-((s[:, 0].log() - np.log(float(name[7:]))) / .5) ** 2 / 2)      # (without a doubt: it learns around one distance)
        x = torch.cat([(says - mean) / std] + ([s.log()] if own else []), 1)
        opt = torch.optim.AdamW(net.parameters(), 3e-3, weight_decay=1e-2)
        for step in range(1500):
            i = torch.multinomial(weight, 512, replacement=True)
            y = net(x[i])
            left = (need[i] - (y[:, :3].softmax(-1)[:, 1:, None] * e[i]).sum(1)) / unit
            loss = (y[:, 3:] + .5 * torch.stack([left[:, :2].square().sum(-1) / 2, left[:, 2].square()], -1) * (-2 * y[:, 3:]).exp()).mean()      # how far off it still is, foreseen
            opt.zero_grad(), loss.backward(), opt.step()
        got[name] = dict(net=net.state_dict(), mean=mean, std=std)
        print(name, f"loss {loss.item():.3f}")
    torch.save(got, out)


def walk(n, robot, way, judges):
    """The places it believed in [T, 3], where everything was filed, and how much it trusted the answers at each step."""
    import torch
    torch.set_num_threads(1)
    seen = true, rel, solid, _ = life(n)
    T, noise = len(true), drift.ROBOTS[robot]
    steps, rng = drift.sensed(true, noise, np.random.default_rng([7, n])), np.random.default_rng([8, n])
    x, filed, trust = np.zeros((T, 3)), np.zeros((T, 81, 3), np.float32), np.full(T, np.nan)
    row, cell = np.nonzero(solid)
    upto, x[0], var = np.searchsorted(row, np.arange(T + 1)), true[0], np.array([.02 ** 2, (.15 * .02) ** 2])
    if way:
        every, name = way
        j = judges[name]
        net = judge(name == "doubt")
        net.load_state_dict(j["net"])
    for t in range(T):
        if t:
            x[t] = drift.ahead(x[t - 1], steps[t - 1])
            var = var + drift.doubt(np.linalg.norm(steps[t - 1, :2]), noise)[[0, 2]]
        if way and t > OLD + 5 and t % every == 0:
            e, says = ask(x[t], t, seen, filed, row, cell, upto[t - OLD], rng)
            z = (torch.tensor(says, dtype=torch.float) - j["mean"]) / j["std"]
            with torch.no_grad():
                y = net(torch.cat([z, torch.tensor([.5 * np.log(var[0])], dtype=torch.float)]) if name == "doubt" else z).double().numpy()
            g = np.exp(y[:3] - y[:3].max())
            g /= g.sum()
            x[t] += g[1:] @ e
            trust[t] = 1 - g[0]
            var = np.minimum(var, np.exp(2 * y[3:]) * [1., .15 ** 2]) + 1e-6
        filed[t] = lay(rel[t], x[t])
    return x, filed, trust, seen


def run(out, judges, n, robot, ways):
    import torch
    judges, rows = torch.load(judges), {}
    for name in ways.split(","):
        x, filed, trust, (true, rel, solid, _) = walk(int(n), robot, WAYS[name], judges)
        prior, known = before(true, rel, solid, .25), (before(true, rel, solid, .5)[0] >= 0).sum(1) / np.maximum(solid.sum(1), 1)
        out_ = []
        for t in range(200, 1001, 10):
            c = np.flatnonzero(prior[0, t] >= 0)
            out_ += [(t, d) for d in np.linalg.norm(lay(rel[t, c], x[t]) - filed[prior[0, t, c], prior[1, t, c]], axis=1)]
        rows[name], rows[name + "|trust"] = np.array(out_, np.float32), np.stack([known, trust], 1).astype(np.float32)
    np.savez_compressed(out, maze=int(n), robot=robot, **rows)


def table(*paths):
    got = [np.load(p) for p in paths]
    for robot in drift.ROBOTS:
        z = [q for q in got if str(q["robot"]) == robot]
        if not z:
            continue
        ids = sorted({int(q["maze"]) for q in z})
        draw = np.random.default_rng(0).integers(len(ids), size=(4000, len(ids)))
        names = [w for w in WAYS if any(w in q for q in z)]
        of = lambda w, d: np.array([np.mean(next(q[w] for q in z if int(q["maze"]) == i and w in q)[:, 1] < d) for i in ids])
        say = lambda v: "{:4.0f} [{:.0f}, {:.0f}]".format(100 * v.mean(), *(100 * np.percentile(v[draw].mean(1), [2.5, 97.5])))
        print(f"\n{robot} robot, {len(ids)} mazes{'':16s}newest old memory within 25 cm of where it looks, %      within 50 cm, %      trust in the answers where the view was known / new")
        for w in names:
            t = np.concatenate([q[w + "|trust"] for q in z if w in q])
            t = t[~np.isnan(t[:, 1])]
            told = f"{t[t[:, 0] > .75, 1].mean():.2f} / {t[t[:, 0] < .25, 1].mean():.2f}" if len(t) else ""
            print(f"  {w:20s}{say(of(w, .25)):>30s}{say(of(w, .5)):>28s}{told:>28s}")
        pairs = [(a, b) for a, b in (("every-doubt", "eighth-doubt"), ("every-answers", "eighth-answers"), ("every-doubt", "every-answers")) for a in [next((n for n in names if n.startswith(a)), None)] for b in [next((n for n in names if n.startswith(b)), None)] if a and b]
        for a, b in pairs if len(names) <= 5 else []:
            v = of(a, .25) - of(b, .25)
            print("    {} over {}: {:+.0f} points [{:+.0f}, {:+.0f}]".format(a, b, 100 * v.mean(), *(100 * np.percentile(v[draw].mean(1), [2.5, 97.5]))))
    new = np.concatenate([q["never|trust"] for q in got if "never" in q])[:, 0].reshape(-1, 1001)
    print("\nSteps at which it had seen less than a quarter of the view 65 steps ago or more (spots of 50 cm): " + ", ".join(f"{100 * (new[:, a:b] < .25).mean():.0f}% of steps {a} to {b}" for a, b in ((65, 250), (250, 500), (500, 1001))))
    longest = [max((len(s) for s in "".join("x" if q < .25 else " " for q in life_[65:]).split()), default=0) for life_ in new]
    print(f"The longest such stretch of a life: {np.median(longest):.0f} steps (median; from {min(longest)} to {max(longest)})")


if __name__ == "__main__":
    {"collect": collect, "learn": learn, "walk": run, "table": table}[sys.argv[1]](*sys.argv[2:])
