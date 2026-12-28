"""Does it do as its teacher would, in mazes that it has never seen, and what does it owe its memory and its instruction? The 96 recorded DEV mazes, 48 of each size. The trainer's own passes without a gradient, with
looks drawn anywhere (as in every earlier judge of these mazes).

    examine.py [CHECKPOINT]        # -> examine.npz, examine.json and a table; from the finished run if no checkpoint is named

The walks, each asked twice for different things: the same mazes, looks and draws of memories; the instruction, and the rewards that follow from it, differ (sit). Three situations, by what the teacher knows at that
moment: the thing asked for is in view (it fills 25 pixels); it was noticed before and is under that (in 5% of the cases a few pixels still show: Codex); it was never noticed, and he explores.

The instruction alone (turned): right after a genuine reward, all that was lived as it was recorded, another thing is asked for, then a third. Two answers from one and the same past. Whoever doesn't hear the
instruction gives the same command twice, and the right ones differ: it never gets both. Codex's test and its panel of 863 legal pairs (20261228_aw16_review/switch.py), here in the trainer's passes.
"""
import copy, json, sys

from aw16 import BASE, D, HERE, M, MO, OUT, SET, TR, np, settings, torch
from lessons import Lessons, asked, facts
from play import made

BLOCK, PANEL = 64, HERE.parent / "20261228_aw16_review/switch_panel.json"


@torch.no_grad()
def lived(model, cfg, s, frames, dice, branches=lambda c, at: ()):
    """The trainer's passes over the streams s, from their first frame, block by block -> the block, what the motor is given of it (motor.Seen), and the store, its rows and their key made; and None. branches: a function
    of the block and its first step -> other versions of it, [(block, name)]: each is passed through first, from the same past, and given with its name; then the block as it is, which writes over them and goes on."""
    P, n, dev, den = cfg["data"]["context_prefix"], len(s.cur), next(model.parameters()).device, model.denoiser
    st = den.place.store(n, frames + P, dev, blank=P)
    carry, cache, record = model.belief.initial(n, dev), torch.zeros(n, P + 1, cfg["belief"]["width"], device=dev), model.record.zero(n, dev)
    while st.t < frames + P:
        c = s.next(min(BLOCK, frames + P - st.t))
        with TR.autocast(dev, cfg):
            now = {k: torch.as_tensor(c[k][:, P - 1:P + 1], device=dev) for k in ("reward", "terminated", "first", "valid", "prev_action")}
            den.place.settle(st, now, 1, model.outcome.surprise(cache[:, -1], now["reward"][:, 1], now["terminated"][:, 1]))
        state = dice.get_state()
        for block, name in (*branches(c, st.t - P), (c, None)):
            dice.set_state(state), torch.manual_seed(st.t)               # (the same draws for all of them, and at every sitting: the world's own too, the noise in which it takes its notes: Codex)
            aside = []
            with TR.autocast(dev, cfg):
                _, *after = TR.p1_losses(model, block, carry, cache.clone(), cfg, np.zeros(n, bool), 0, record, st, aside=aside)
                seen = MO.overhear(model, cfg, aside[0], st, dice)
            yield {k: v[:, P:] for k, v in block.items()}, seen, st, name
        carry, cache, record = after
        st.t += c["ts"].shape[1] - P


def answers(motor, fields, store, seen, past, dice, cfg):
    """The motor's logits [n, S, 6] on a block; past: {stream: its own last thoughts}, renewed. A stream at a time (6 GB card)."""
    out = []
    for j in range(len(seen.row)):
        with TR.autocast(motor.start.device, cfg):
            logits, past[j] = motor(fields, store.lanes(slice(j, j + 1)), seen.streams(slice(j, j + 1)), past.get(j), draw=dice)
        out.append(logits.float().cpu().numpy())
    return np.concatenate(out)


def neighbour(st):
    """The store with every stream's memories in its neighbour's place: another maze of the same size, as long lived (the streams began together)."""
    z = copy.copy(st)
    for k in (*st.ROWS, "key", "kin"):
        setattr(z, k, getattr(st, k).roll(1, 0))
    return z


@torch.no_grad()
def sit(parts, eps, seed, frames=1001):
    """The mazes eps, all of one size, side by side, asked for what `seed` draws (all else is the same whatever the seed) -> per maze and frame: which maze, the thing asked for, what the teacher would do, whether he has noticed it and sees it; and what the
    motor answers with its own memories, and with another maze's."""
    model, cfg, motor, _ = parts
    dev, f, rows = motor.start.device, model.denoiser.place.fields, []
    s, dice, draw = Lessons(eps, len(eps), cfg["data"]["context_prefix"], 1, None, cfg["data"]["corpora"]), torch.Generator(dev).manual_seed(1), np.random.default_rng([seed, 16])
    for w, u in s.cur:
        q = s.known(w)
        s.visits[u] = w, *asked(q["touched"], len(q["colours"]), draw.integers(len(q["colours"])), draw)
    games = [(w, goal) for w, goal, _ in (s.visits[u] for _, u in s.cur)]
    past = {"own": {}, "other": {}}
    for c, seen, st, _ in lived(model, cfg, s, frames, dice):
        said, state = {}, dice.get_state()
        for who, store in (("own", st), ("other", neighbour(st))):
            dice.set_state(state)                                        # (the same draws for both)
            said[who] = answers(motor, f, store, seen, past[who], dice, cfg)
        t = c["ts"]
        at = lambda name: np.stack([s.known(w)[name][np.minimum(x, eps[w].T - 1), goal[x]] for (w, goal), x in zip(games, t)])
        rows.append(dict(maze=np.repeat([[int(eps[w].key.split(":")[1]) * 24 + int(eps[w].key.split(":")[2])] for w, _ in games], t.shape[1], 1), t=t, goal=np.stack([goal[x] for (_, goal), x in zip(games, t)]),
                         teach=c["teach"], noticed=at("noticed"), shown=at("shown"), **said))
    return {k: np.concatenate([r[k] for r in rows], 1).reshape(-1, *rows[0][k].shape[2:]) for k in rows[0]}


@torch.no_grad()
def turned(parts, eps, panel):
    """The instruction alone. panel: {maze: {step: [[one thing, another, the teacher's command for each, for how many steps neither has been in view], ..]}} -> a row per pair: maze, step, those steps, the two right
    commands, and the motor's logits under each instruction."""
    model, cfg, motor, _ = parts
    dev, fields, P = motor.start.device, model.denoiser.place.fields, cfg["data"]["context_prefix"]
    s, dice, said, past = Lessons(eps, len(eps), P, 1, None, cfg["data"]["corpora"]), torch.Generator(dev).manual_seed(1), {}, {}
    games = [eps[w].key for w, _ in s.cur]
    for w, u in s.cur:                                                   # (as they were recorded)
        s.visits[u] = w, s.known(w)["goal"].astype(np.int64), np.r_[np.float32(0), D.episode_fields(eps[w])["rewards"].numpy()]
    ask = [[(int(t), o) for t, rows in panel.get(g, {}).items() for o in sorted({x for r in rows for x in r[:2]})] for g in games]

    def branches(c, at):
        """One thing asked for at one step in each stream: as many versions of the block as its busiest stream has."""
        jobs = [[(t, o) for t, o in q if at <= t < at + c["ts"].shape[1] - P] for q in ask]
        for i in range(max(map(len, jobs))):
            z, now = {**c, "felt": c["felt"].copy()}, {}
            for j, q in enumerate(jobs):
                if i < len(q):
                    (t, o), now[j] = q[i], (*q[i], q[i][0] - at)
                    z["felt"][j, P + t - at, -3:] = facts()[games[j]]["colours"][o].numpy()
            yield z, now
    for _, seen, st, now in lived(model, cfg, s, 1 + max((t for q in ask for t, _ in q), default=0), dice, branches):
        logits = answers(motor, fields, st, seen, past if now is None else dict(past), dice, cfg)                    # (a branch leaves no thoughts behind)
        for j, (t, o, i) in (now or {}).items():
            said[games[j], t, o] = logits[j, i]
    return [dict(maze=g, t=int(t), age=age, truth=(a, b), logits=(said[g, int(t), i].tolist(), said[g, int(t), k].tolist())) for g in games for t, rows in panel.get(g, {}).items() for i, k, a, b, age in rows]


def turning(rows):
    """How often it gives both right commands; how often it leans the right way: the two right answers likelier than the two exchanged (a half by chance); over all pairs, and over those with neither thing in view for 65
    steps. 95% intervals: whole mazes drawn again."""
    out = {}
    for name, some in (("all pairs", rows), ("neither in view for 65 steps", [r for r in rows if r["age"] >= 65])):
        if not some:
            continue
        mazes, of = np.unique([r["maze"] for r in some], return_inverse=True)
        draws, n = np.random.default_rng(0).integers(len(mazes), size=(4000, len(mazes))), np.bincount(of)
        for what, x in (("both right", [tuple(np.argmax(r["logits"], 1)) == tuple(r["truth"]) for r in some]),
                        ("leans the right way", [.5 + .5 * np.sign(round((p := np.array(r["logits"]))[0, a] + p[1, b] - p[0, b] - p[1, a], 5)) for r in some for a, b in [r["truth"]]])):
            total = np.bincount(of, np.array(x, float), len(mazes))
            out[f"{what}, {name}"] = [float(np.mean(x)), *np.percentile(total[draws].sum(1) / n[draws].sum(1), (2.5, 97.5)).tolist(), len(some)]
    return out


def table(z):
    """The readings of two sittings z = [first, second] of the same mazes. 95% intervals: whole mazes drawn again."""
    out, one = {}, {k: np.concatenate([q[k] for q in z]) for k in z[0]}
    mazes, of = np.unique(one["maze"], return_inverse=True)
    draws = np.random.default_rng(0).integers(len(mazes), size=(4000, len(mazes)))

    def mean(x, i):
        """The mean of x, one number per moment, whose mazes are i; its interval; how many moments."""
        total, n = np.bincount(i, x, len(mazes)), np.bincount(i, None, len(mazes))
        b = total[draws].sum(1) / np.maximum(n[draws].sum(1), 1)
        return [float(total.sum() / max(n.sum(), 1)), *np.percentile(b, (2.5, 97.5)).tolist(), int(n.sum())]
    nats = lambda l: np.logaddexp.reduce(l, -1) - np.take_along_axis(l, np.maximum(one["teach"], 0)[:, None], 1)[:, 0]
    seen, shown, lesson = one["noticed"] > 0, one["shown"] > 0, one["teach"] >= 0
    for name, on in (("all", lesson), ("in view", lesson & shown), ("must remember it", lesson & seen & ~shown), ("explores", lesson & ~seen & ~shown)):
        right = {w: (one[w].argmax(-1) == one["teach"]).astype(float) for w in ("own", "other")}
        out[name] = dict(right=mean(right["own"][on], of[on]), nats=mean(nats(one["own"])[on], of[on]), memory=mean((right["own"] - right["other"])[on], of[on]))
    key = [q["maze"].astype(np.int64) * 10_000 + q["t"] for q in z]
    a, b = np.argsort(key[0]), np.argsort(key[1])
    assert np.array_equal(key[0][a], key[1][b])
    p, q = ({k: v[i] for k, v in s.items()} for s, i in ((z[0], a), (z[1], b)))                                          # the same moment of the same walk, asked for two things
    both = (p["goal"] != q["goal"]) & (p["teach"] != q["teach"]) & (p["teach"] >= 0) & (q["teach"] >= 0)
    for name, on in (("both hidden, both noticed", both & (p["noticed"] > 0) & (q["noticed"] > 0) & (p["shown"] == 0) & (q["shown"] == 0)), ("any two", both)):
        i, right = np.searchsorted(mazes, p["maze"][on]), (p["own"].argmax(-1) == p["teach"]) & (q["own"].argmax(-1) == q["teach"])
        out["the same walk under two standing instructions, " + name] = dict(right=mean(right[on].astype(float), i))
    return out


def main(checkpoint=BASE / "latest.pt"):
    parts, eps, panel, rows = made(checkpoint), D.load_split(settings())["dev"], json.loads(PANEL.read_text()), []
    n, by_size = parts[1]["data"]["streams"] // parts[1]["motor"]["accumulate"], {}                                      # n mazes side by side: as many as the trainer's microbatch (6 GB card)
    for e in eps:
        by_size.setdefault(len(facts()[e.key]["colours"]), []).append(e)                                                 # (three things in a small maze, six in a large one)
    by_size = {k: v[:SET["exam"]["mazes"] // 2] for k, v in by_size.items()}
    z = []
    for seed in (1, 2):
        z.append([sit(parts, group[a:a + n], seed) for group in by_size.values() for a in range(0, len(group), n)])
    z = [{k: np.concatenate([q[k] for q in s]) for k in s[0]} for s in z]
    np.savez_compressed(OUT / "examine.npz", **{f"{k}_{i}": v for i, s in enumerate(z) for k, v in s.items()})
    for group in by_size.values():
        some = [e for e in group if e.key in panel]
        rows += [r for a in range(0, len(some), n) for r in turned(parts, some[a:a + n], panel)]
    out = table(z)
    (OUT / "examine.json").write_text(json.dumps({**out, "the instruction alone": turning(rows), "pairs": rows}, indent=1) + "\n")
    for name, r in turning(rows).items():
        print(f"the instruction alone: {name:52s} {100 * r[0]:6.2f} [{100 * r[1]:.2f}, {100 * r[2]:.2f}]%   ({r[3]} pairs)")
    for name, r in out.items():
        show = lambda q, by=100: f"{by * q[0]:6.2f} [{by * q[1]:.2f}, {by * q[2]:.2f}]"
        print(f"{name:50s} right {show(r['right'])}%" + (f"   nats {show(r['nats'], 1)}   lost with another maze's memories {show(r['memory'])} points" if "nats" in r else "") + f"   ({r['right'][3]} moments)")


if __name__ == "__main__":
    TR.pin_kernels()
    torch.cuda.set_per_process_memory_fraction(.868)
    main(*sys.argv[1:])
