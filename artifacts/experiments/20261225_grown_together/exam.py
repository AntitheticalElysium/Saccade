"""What does the motor do with its memory, and do the askers ask well? (PLAN.md, claims 2, 3 and 4.) On held-out games that nobody learned from.

    NEW=1 ./run.sh craftax|maze exam.py take CHECKPOINT OUT.npz [WORLDS]      # the motor's answers under each condition, what the questions lean on, and the tables
    NEW=1 ./run.sh craftax|maze exam.py search CHECKPOINT motor|world [WORLDS]      # are there better weights than the ones it learned? the motor's, or the world's
    NEW=1 ./run.sh craftax|maze exam.py table OUT.npz
    NEW=1 ./run.sh craftax|maze exam.py friction LOG.jsonl                    # does a step of one asker on the shared key undo the other's?

Conditions: the same frames, looks, world, weights and draws of memories; only what the motor's questions may reach changes.
    own               its world's memory
    another world's   the memory of another held-out world, asked from where that one was made
    none              nothing to recall: what the present, its last thoughts and Mamba do alone
    last 64 steps     its own, but nothing older
    handed over       (mazes) only the memories that show the thing asked for: the search is done for it
    without FIELD     that field counts for nothing in any of its questions (redundant fields hide each other: read them together)

What a moment needs is told by someone who forgets (needs.py; needs_maze.py), who also says what is best there (the expert's favourite command, the teacher's):
    old memory        whoever it watches would do something else, had it forgotten what is older than 64 steps
    recent will do    it would do the same
"""
import json, sys, time
from pathlib import Path

import numpy as np
import torch

import judge as J
from saccade import data as D, model as M, motor as MO, train as TR, watch as WA

DEV, P, S, MAZE = J.DEV, J.P, 64, J.MAZE
CHUNKS, SKIP, DRAWN = 8, 8, 8192                                         # windows per world; a window's first frames, whose last thoughts are missing, aren't read; memories drawn
RUNS = Path.home() / ".cache/saccade_runs"
LABELS = RUNS / "20261225_grown_together/any"                             # the mazes' teacher, who gave the lessons too (corrected on 26 December: needs_maze.py)
NEEDS = ("old memory", "recent will do", "not told")
FAR = (1, 2, 3, 4)                                                       # judge.KINDS where memory has something to say


def load(path):
    ck = torch.load(path, weights_only=False, map_location="cpu", mmap=True)
    model = M.M0(ck["cfg"]).to(DEV).eval().requires_grad_(False)
    model.load_state_dict(ck["model"])
    w = MO.Watcher(model, ck["cfg"], DEV, 0)
    w.motor.load_state_dict(ck["motor"]["motor"])
    w.motor.eval().requires_grad_(False)
    w.motor.entries = DRAWN
    return model, ck["cfg"], w


def games(cfg):
    """The held-out worlds, each a list of its lives; mazes: the large ones among the probes, whose needs are known."""
    split = D.load_split(cfg)
    if MAZE:
        return [[e] for e in split["probe"] if D.episode_fields(e)["size"] == 15 and (LABELS / f"labels-{int(e.key.split(':')[1]):05d}.npz").exists()]
    dev = [e for e in split["dev"] if e.world]
    return [[dev[i] for i in w] for w in D.worlds(dev)]


def needs(world, goal=None):
    """Per frame of a world: what is best there (none: no lesson, or not told), and what the moment needs (an index of NEEDS)."""
    if MAZE:
        _, g, j = world[0].key.split(":")
        z = np.load(LABELS / f"labels-{int(g):05d}.npz")[f"{j}_any"]      # [T, 6 things x (nothing forgotten, things forgotten, layout forgotten)]
        t = np.minimum(np.arange(world[0].T + 1), len(z) - 1)
        full, things, layout = (z[t, goal + 6 * k].astype(int) for k in range(3))
        seen = WA.facts()[world[0].key]["shown"].numpy()[t, goal] > 0
        return full, np.where(full >= WA.MAZE_LOST, 2, np.where(~seen & ((full != things) | (full != layout)), 0, 1))
    g = world[0].shard
    z, w = np.load(RUNS / f"20261225_grown_together/needs-{g}.npz"), int(world[0].world) - g * 24
    full, short = z[f"{w}_full"].astype(int), z[f"{w}_short"].astype(int)
    first = np.cumsum([0] + [e.T for e in world])                        # each life's first command
    step = np.concatenate([np.r_[np.arange(e.T) + at, -1] for e, at in zip(world, first)])       # (its last frame is followed by none)
    told = (step >= 0) & (short[step] < 255)
    return np.where(told, full[step], 17), np.where(told, np.where(short[step] != full[step], 0, 1), 2)


def lanes(place, stores):
    """Several worlds' stores side by side."""
    n = max(s.world.shape[1] for s in stores)
    out = place.store(len(stores), n, DEV, blank=P)
    for i, s in enumerate(stores):
        for k in out.ROWS:
            getattr(out, k)[i, :s.world.shape[1]] = getattr(s, k)[0]
        out.value[:, i, :s.world.shape[1]] = s.value[:, 0]
    return out


def lived(model, cfg, world, n):
    """One held-out world, lived with looks drawn at random (judge.life), and its store. Mazes: asked again (watch.Lessons), like the lessons."""
    seed, keep = [1, world[0].shard, world[0].slot], D.gather
    if not MAZE:
        return J.life(model, cfg, world, seed)
    s = WA.Lessons(world, 1, 0, n, None)
    v = s.visits[s.cur[0][1]]

    def gather(*a):
        c = keep(*a)
        t = c["ts"][0]
        c["felt"][0, :, -3:], c["reward"][0] = WA.facts()[world[0].key]["colours"].numpy()[v["goal"][t]], v["reward"][t]
        return c
    D.gather = gather
    try:
        w, st = J.life(model, cfg, world, seed)
    finally:
        D.gather = keep
    return w | {"goal": v["goal"]}, st


class Window:
    """Frames a to a + S of a world, as the motor meets them; and the memories drawn for them, the same under every condition."""

    def __init__(self, model, cfg, w, store, lane, a):
        j = torch.arange(a - P, a + S, device=DEV)
        ok, j = (j >= 0)[None], j.clamp(min=0)
        c = {**{n: v[:, j] for n, v in w["c"].items() if n != "frames"}, "valid": ok}
        aside = dict(x=tuple(z[:, j] for z in w["P"].parts()), memory=(model.belief.memory(w["before"][:, j]), w["record"][:, j.cpu()].to(DEV)), before=w["before"][:, j[P:]].float(),
                     after=w["after"][:, j[P:]].float(), c=c)
        at = store.lanes(slice(lane, lane + 1))
        at.t = a + P
        self.seen = MO.look_on(model, cfg, aside, at, torch.Generator(DEV).manual_seed(a))
        self.store, self.lane, self.a, self.kept = store, lane, a, {}

    def to(self, device):
        """What it sees is large: kept aside until it is asked."""
        self.seen = MO.Seen(**MO.each(self.seen.__dict__, lambda x: x.to(device)))
        return self

    def memories(self, w, lane, keep):
        if lane in self.kept:
            return self.kept[lane]
        got = w.motor.remember(w.fields, self.store, self.seen, whose=torch.tensor([lane], device=DEV), draw=torch.Generator(DEV).manual_seed(self.a)), w.motor.drawn
        if keep:
            self.kept[lane] = got
        return got


def answer(w, win, lane=None, reach=None, tilt=None, keep=True):
    """The motor's logits for the frames of a window. lane: whose memories (None: their own world's); reach: which of them may be reached; tilt: see Tilt."""
    mo = w.motor
    (k, v, bulk), drawn = win.memories(w, win.lane if lane is None else lane, keep)
    column, was = k[:, 1:, mo.D + 1], None
    if reach is not None:
        was = column.clone()
        column[~reach(win.seen, *drawn)] = -1e4                          # (what isn't a memory is out of reach: motor.remember)
    mo.remember = lambda *a, **b: (k, v, bulk)
    try:
        with Tilt([a.question for a in mo.asks.values()], tilt):
            return mo(w.fields, win.store, win.seen)[0][0]
    finally:
        del mo.remember
        if was is not None:
            column.copy_(was)


class Tilt:
    """Questions whose weights are turned up or down, the same for all of them: {"part": [P] added to the log of the shares, "sharp", "fresh": added to their logs}."""

    def __init__(self, questions, tilt):
        self.q, self.t = questions if tilt else [], tilt

    def __enter__(self):
        self.kept = [(q.lean0.data, q.sharp0.data, q.fresh0.data) for q in self.q]
        for q in self.q:
            q.lean0.data, q.sharp0.data, q.fresh0.data = q.lean0.data + self.t["part"][:q.P], q.sharp0.data + self.t.get("sharp", 0.), q.fresh0.data + self.t.get("fresh", 0.)

    def __exit__(self, *a):
        for q, was in zip(self.q, self.kept):
            q.lean0.data, q.sharp0.data, q.fresh0.data = was


class Lean:
    """What an asker's questions lean on, over all that they ask while `on`: the share of each part, the sharpness, the weight on recency (geometric means)."""

    def __init__(self, questions):
        self.sum, self.on = 0., False
        for q in questions:
            q.register_forward_hook(self.note)

    def note(self, module, given, out):
        if self.on:
            _, count, fresh, _ = out
            sharp = count.sum(-1, keepdim=True)
            z = torch.cat([count / sharp, sharp.log(), fresh[..., None].log(), torch.ones_like(sharp)], -1)
            self.sum = self.sum + z.flatten(0, -2).double().sum(0)

    def read(self, fields):
        m = (self.sum[:-1] / self.sum[-1]).cpu().numpy()
        return {**{n: float(m[i].sum()) for n, i in fields.items()}, "sharpness": float(np.exp(m[-2])), "recency": float(np.exp(m[-1]))}


def groups(f, who):
    """{field: the parts of an asker's questions that are its views}. Mamba asks moments, not things; the motor also asks where things are and where it stood."""
    n = 0 if who == "mamba" else len(f.things) * f.views
    out = {m: [i * f.views + v for v in range(f.views)] for i, m in enumerate(f.things) if n}
    out |= {m: [n + i * f.views + v for v in range(f.views)] for i, m in enumerate(f.moments) if bool(f.on[i])}
    n += f.slots * f.views
    return out | ({"where": [n, n + 1], "stood": [n + 2, n + 3, n + 4]} if who == "motor" else {})


def thing_asked(world, goal, store):
    """Mazes: which memories show the thing asked for at the asking frame: within .62 m of it, above the floor."""
    at = WA.facts()[world[0].key]["objects"][:, :2].to(DEV)
    goal = torch.as_tensor(goal, device=DEV)

    def reach(seen, lane, row, cell, ok):
        p = store.point[lane[:, None], row, cell]
        o = at[goal[(seen.row.flatten() - P).clamp(max=len(goal) - 1)]]
        return ((p[..., :2] - o[:, None]).norm(dim=-1) < .62) & (p[..., 2] > .08) & (p[..., 3] < MO.FAR)
    return reach


def walk(model, cfg, w, few, chunks=CHUNKS):
    """Held-out worlds two by two, each lived whole: yields (world's number, its lives, its fields, the pair's store, its lane, where the read windows begin, what is best, needs)."""
    every = games(cfg)
    pick = np.linspace(0, len(every) - 1, min(int(few or len(every)), len(every))).astype(int)
    pick, tic = pick[:len(pick) // 2 * 2], time.time()
    for n in range(0, len(pick), 2):
        two = [lived(model, cfg, every[i], int(i)) for i in pick[n:n + 2]]
        store = lanes(model.denoiser.place, [s for _, s in two])
        store.rekey(w.fields, store.world.shape[1])
        for lane, i in enumerate(pick[n:n + 2]):
            life = two[lane][0]
            L = life["c"]["first"].shape[1]
            begin = np.sort(np.random.default_rng([3, int(i)]).choice(np.arange(3, L // S), min(chunks, L // S - 3), replace=False)) * S
            yield int(i), every[i], life, store, lane, begin, *needs(every[i], life["goal"][:L] if MAZE else None)
        print(f"worlds {n + 2}/{len(pick)}, {time.time() - tic:.0f} s", flush=True)


@torch.no_grad()
def take(path, out, few=None):
    model, cfg, w = load(path)
    none, rows, names = cfg["data"]["actions"], [], None
    parts = {who: groups(w.fields, who) for who in MO.ASKERS}
    lean = dict(zip(MO.ASKERS, (Lean([model.denoiser.place.question]), Lean([model.belief.recollection.question]), Lean([a.question for a in w.motor.asks.values()]))))
    lean["mamba"].on = True                                              # (all along the worlds' lives)
    with TR.autocast(DEV, cfg):
        for i, world, life, store, lane, begin, best, need in walk(model, cfg, w, few):
            for a in map(int, begin):
                lean["denoiser"].on = True
                win = Window(model, cfg, life, store, lane, a)
                lean["denoiser"].on = False
                run = {"own": {}, "another world's": dict(lane=1 - lane), "none": dict(reach=lambda s, l, r, c, ok: torch.zeros_like(ok)),
                       "last 64 steps": dict(reach=lambda s, l, r, c, ok: r >= s.row.flatten()[:, None] - 64)}
                if MAZE:
                    run["handed over"] = dict(reach=thing_asked(world, life["goal"], store))
                for n, ix in parts["motor"].items():
                    run[f"without {n}"] = dict(tilt={"part": torch.zeros(64, device=DEV).index_fill(0, torch.tensor(ix, device=DEV), -1e4)})
                names, got = list(run), []
                for n, k in run.items():
                    lean["motor"].on = n == "own"
                    got.append(answer(w, win, **k))
                lean["motor"].on = False
                logp, t = torch.stack(got, 1).log_softmax(-1)[SKIP:], np.arange(a + SKIP, a + S)                         # [frames, conditions, actions]
                pick = torch.as_tensor(np.where(best[t] < none, best[t], 0), device=DEV)[:, None, None].expand(-1, len(run), 1)
                rows.append(np.concatenate([np.stack([np.full(len(t), i), t, need[t], best[t]], 1), logp.gather(-1, pick)[..., 0].float().cpu().numpy(),
                                            logp.argmax(-1).cpu().numpy()], 1).astype(np.float32))
    np.savez_compressed(out, rows=np.concatenate(rows), names=names, lean=json.dumps({n: l.read(parts[n]) for n, l in lean.items()}))
    table(out)


def drawn(v, ids, draws=4000):
    """A mean over moments with its 95% interval, whole worlds drawn again."""
    _, inv = np.unique(ids, return_inverse=True)
    s, c = np.bincount(inv, v), np.bincount(inv)
    i = np.random.default_rng(0).integers(len(s), size=(draws, len(s)))
    return v.mean(), *np.percentile(s[i].sum(1) / c[i].sum(1), [2.5, 97.5])


def table(path):
    z = np.load(path)
    r, names = z["rows"], [str(n) for n in z["names"]]
    n, show = len(names), lambda v: f"{100 * v[0]:+.1f} [{100 * v[1]:+.1f}, {100 * v[2]:+.1f}]"
    print(f"{path}: {len(r)} moments of {len(np.unique(r[:, 0]))} held-out worlds. How often it does what is best, in %; then what it loses, in points, when something is taken from it")
    for k, need in enumerate(NEEDS[:2]):
        q = r[r[:, 2] == k]
        right = (q[:, 4 + n:] == q[:, 3:4]).astype(float)
        print(f"\n{need}: {len(q)} moments; as it is {show(drawn(right[:, 0], q[:, 0]))}, {-q[:, 4].mean():.3f} nats")
        for c in range(1, n):
            print(f"    {names[c]:20s}{show(drawn(right[:, 0] - right[:, c], q[:, 0])):>28s}      {(q[:, 4] - q[:, 4 + c]).mean():+.3f} nats")
    for who, l in json.loads(str(z["lean"])).items():
        print(f"\n{who} leans on: " + ", ".join(f"{a} {100 * v:.0f}%" for a, v in list(l.items())[:-2]) + f"; sharpness {l['sharpness']:.1f}, recency {l['recency']:.2f}")


class Rows(dict):
    """The stretches of a world's record that will be read (judge.draw), and nothing else: whole, it takes .4 GB of memory per world."""

    def __getitem__(self, at):
        return super().__getitem__((at[1].start, at[1].stop))


@torch.no_grad()
def search(path, asker, few=24, levels=(-3., -1.5, 1.5, 3.)):
    """Claim 2: turn each field, the sharpness and the recency up and down, for all of an asker's questions together, and keep what helps; chosen on half of the worlds, read on
    the other half. The motor: how often it does what is best where an old memory is needed. The world: its error, in its own codes, on the cells of claim 1 (judge.py), each
    kind counting the same. One asker per process: what the motor saw of its windows fills several GB."""
    model, cfg, w = load(path)
    place = model.denoiser.place
    with TR.autocast(DEV, cfg):
        wins = []
        for i, world, life, store, lane, begin, best, need in walk(model, cfg, w, few, chunks=2) if asker == "motor" else ():
            for a in map(int, begin):
                on = (need[a:a + S] == 0) & (np.arange(S) >= SKIP)
                if on.any():
                    wins.append((i, Window(model, cfg, life, store, lane, a).to("cpu"), torch.as_tensor(best[a:a + S], device=DEV), torch.as_tensor(on, device=DEV)))

        def motor(tilt, among):
            """Its misses, in %."""
            right = []
            for i, win, best, on in wins:
                if i in among:
                    right.append(((answer(w, win.to(DEV), tilt=tilt, keep=False).argmax(-1) == best) & on).sum())
                    win.to("cpu")
            return 100 * (1 - float(sum(right)) / float(sum(on.sum() for i, _, _, on in wins if i in among))), None
        if asker == "motor":
            return turn(motor, "the motor: misses, in %", sorted({x[0] for x in wins}), groups(w.fields, "motor"), levels)
        panel, sights = J.Panel(D.load_split(cfg)), []
        for n in np.linspace(0, len(panel.worlds) - 1, int(few)).astype(int):
            times, kind = panel.frames(n)
            life, st = J.life(model, cfg, panel.worlds[n], [0, panel.worlds[n][0].shard, panel.worlds[n][0].slot])
            st.rekey(w.fields, st.t)
            life["c"].pop("frames")
            rich = np.argsort(-np.isin(kind, FAR[1:]).sum(1), kind="stable")[:6]                  # the frames with most of the rarer kinds
            life["record"] = Rows({(max(0, t - P), t + 1): life["record"][:, max(0, t - P):t + 1].clone() for t in map(int, times[rich])})
            sights.append((n, life, st, [(int(times[j]), torch.as_tensor(kind[j], device=DEV)) for j in rich]))
        base = {}

        def world(tilt, among):
            """Its error on each kind of cell, against its error as it is."""
            total = torch.zeros(len(J.KINDS), 2, device=DEV)
            with Tilt([place.question], tilt):
                for n, life, st, frames in sights:
                    for t, kind in frames if n in among else ():
                        e = (J.draw(model, cfg, life, st, t, none=False)[0] - life["P"].p[0, t].float()).square().mean((0, 2))
                        ok = kind >= 0
                        total.index_add_(0, kind[ok], torch.stack([e, torch.ones_like(e)], 1)[ok])
            e = (total[:, 0] / total[:, 1]).cpu().numpy()
            e = e / base.setdefault(tuple(among), e)
            return 100 * float(np.nanmean(e[list(FAR)])), {J.KINDS[k]: round(100 * float(e[k]), 1) for k in FAR if np.isfinite(e[k])}
        turn(world, "the world: error, in % of what it is", sorted({x[0] for x in sights}), groups(w.fields, "denoiser"), levels)


def turn(run, name, ids, fields, levels):
    """Greedy, knob by knob: run(tilt, worlds) -> (what should be small, details)."""
    before, after, tic = [], [], time.time()
    for h in (0, 1):
        mine, others = ids[h::2], ids[1 - h::2]
        tilt = {"part": torch.zeros(64, device=DEV), "sharp": 0., "fresh": 0.}
        low = run(tilt, mine)[0]
        for knob in [*fields, "sharpness", "recency"]:                   # (until 26 December the first was called "sharp", like a field, which was turned twice in its place)
            start = tilt
            for by in levels:
                new = {**start, "part": start["part"].clone()}
                if knob in fields:
                    new["part"][fields[knob]] += by
                else:
                    new[{"sharpness": "sharp", "recency": "fresh"}[knob]] += by / 2
                s = run(new, mine)[0]
                if s < low:
                    low, tilt = s, new
        turned = {k: round(float(tilt["part"][v[0]]), 1) for k, v in fields.items() if tilt["part"][v[0]]} | {n: tilt[k] for n, k in (("sharpness", "sharp"), ("recency", "fresh")) if tilt[k]}
        before.append(run({"part": torch.zeros(64, device=DEV)}, others)[0])
        s, more = run(tilt, others)
        after.append(s)
        print(f"{name}: chosen on half of the worlds ({low:.1f} there), read on the others: {before[-1]:.1f} -> {after[-1]:.1f}; turned {turned}{'' if more is None else f'; {more}'}", flush=True)
    print(f"{name}: with its own weights {np.mean(before):.1f}, with the best found {np.mean(after):.1f}; {time.time() - tic:.0f} s", flush=True)


def friction(log, block=8, draws=4000):
    """Claim 4 (motor.meeting): of what an asker's own steps on the shared key gain it, how much another's steps undo, in % with its 95% interval (blocks of 200 updates drawn
    again); less than nothing: they help. Over the whole key, then field by field."""
    rows = [l for l in map(json.loads, open(log)) if "key_met" in l]
    names, r = list(rows[0]["key_met"]), np.array([list(l["key_met"].values()) for l in rows])                         # [readings, fields, askers, askers]
    print(f"{log}: updates {rows[0]['update']} to {rows[-1]['update']}")
    for name, z in [("the whole key", r.sum(1))] + [(n, r[:, i]) for i, n in enumerate(names)]:
        b = np.array([z[i:i + block].sum(0) for i in range(0, len(z), block)])
        s = b[np.random.default_rng(0).integers(len(b), size=(draws, len(b)))].sum(1)
        for i, who in enumerate(MO.ASKERS):
            own = z[:, i, i].sum()
            show = lambda j: "{} {:.1f} [{:.1f}, {:.1f}]".format(MO.ASKERS[j], -100 * z[:, i, j].sum() / own, *np.percentile(-100 * s[:, i, j] / s[:, i, i], [2.5, 97.5]))
            print(f"  {name:14s} {who:9s}" + ("; ".join(["undone, in %, by the " + show(j) for j in range(3) if j != i]) if own > 0 else "no gain of its own"), f"({100 * own / r[:, :, i, i].sum():.0f}% of its gains)")


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if a not in ("craftax", "maze")]
    {"take": take, "table": table, "search": search, "friction": friction}[args[0]](*args[1:])
