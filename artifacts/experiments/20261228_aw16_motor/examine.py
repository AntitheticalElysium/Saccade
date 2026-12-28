"""Does it do as its teacher would, in mazes that it has never seen, and what does it owe its memory and its instruction? The 48 recorded DEV mazes, each walk asked twice, for different things. The trainer's own
passes without a gradient, with looks drawn anywhere (as in every earlier judge of these mazes).

    examine.py [CHECKPOINT]        # -> examine.npz, examine.json and a table; from the finished run if no checkpoint is named

Three situations, by what the teacher knows at that moment: the thing asked for is in view (it fills 25 pixels); it was noticed before and isn't in view: only a memory can tell where; it was never noticed: he explores.
"""
import copy, json, sys

from aw16 import BASE, D, M, MO, OUT, TR, np, settings, torch
from lessons import Lessons, facts
from play import made

BLOCK = 64


@torch.no_grad()
def lived(model, cfg, s, frames, dice):
    """The trainer's passes over the streams s, from their first frame, block by block -> the block, what the motor is given of it (motor.Seen), and the store, its rows and their key made."""
    P, n, dev, den = cfg["data"]["context_prefix"], len(s.cur), next(model.parameters()).device, model.denoiser
    st = den.place.store(n, frames + P, dev, blank=P)
    carry, cache, record = model.belief.initial(n, dev), torch.zeros(n, P + 1, cfg["belief"]["width"], device=dev), model.record.zero(n, dev)
    while st.t < frames + P:
        c, aside = s.next(min(BLOCK, frames + P - st.t)), []
        with TR.autocast(dev, cfg):
            now = {k: torch.as_tensor(c[k][:, P - 1:P + 1], device=dev) for k in ("reward", "terminated", "first", "valid", "prev_action")}
            den.place.settle(st, now, 1, model.outcome.surprise(cache[:, -1], now["reward"][:, 1], now["terminated"][:, 1]))
            _, carry, cache, record = TR.p1_losses(model, c, carry, cache, cfg, np.zeros(n, bool), 0, record, st, aside=aside)
            seen = MO.overhear(model, cfg, aside[0], st, dice)
        yield {k: v[:, P:] for k, v in c.items()}, seen, st
        st.t += c["ts"].shape[1] - P


def neighbour(st):
    """The store with every stream's memories in its neighbour's place: another maze of the same size, as long lived (the streams began together)."""
    z = copy.copy(st)
    for k in (*st.ROWS, "key", "kin"):
        setattr(z, k, getattr(st, k).roll(1, 0))
    return z


@torch.no_grad()
def sit(parts, eps, seed, frames=1001):
    """The mazes eps, all of one size, side by side, asked for what `seed` draws -> per maze and frame: which maze, the thing asked for, what the teacher would do, whether he has noticed it and sees it; and what the
    motor answers with its own memories, and with another maze's."""
    model, cfg, motor, _ = parts
    dev, f, rows = motor.start.device, model.denoiser.place.fields, []
    s, dice = Lessons(eps, len(eps), cfg["data"]["context_prefix"], seed, None, cfg["data"]["corpora"]), torch.Generator(dev).manual_seed(seed)
    games = [(w, goal) for w, goal, _ in (s.visits[u] for _, u in s.cur)]
    past = {}
    for c, seen, st in lived(model, cfg, s, frames, dice):
        said, state = {}, dice.get_state()
        for who, store in (("own", st), ("other", neighbour(st))):
            dice.set_state(state)                                        # (the same draws for both)
            said[who] = []
            for j in range(len(eps)):                                    # a stream at a time (6 GB card)
                one = slice(j, j + 1)
                with TR.autocast(dev, cfg):
                    logits, past[who, j] = motor(f, store.lanes(one), seen.streams(one), past.get((who, j)), draw=dice)
                said[who].append(logits.float().cpu().numpy())
            said[who] = np.concatenate(said[who])
        t = c["ts"]
        at = lambda name: np.stack([s.known(w)[name][np.minimum(x, eps[w].T - 1), goal[x]] for (w, goal), x in zip(games, t)])
        rows.append(dict(maze=np.repeat([[int(eps[w].key.split(":")[1]) * 24 + int(eps[w].key.split(":")[2])] for w, _ in games], t.shape[1], 1), t=t, goal=np.stack([goal[x] for (_, goal), x in zip(games, t)]),
                         teach=c["teach"], noticed=at("noticed"), shown=at("shown"), **said))
    return {k: np.concatenate([r[k] for r in rows], 1).reshape(-1, *rows[0][k].shape[2:]) for k in rows[0]}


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
        out["under both instructions, " + name] = dict(right=mean(right[on].astype(float), i))
    return out


def main(checkpoint=BASE / "latest.pt"):
    parts, eps = made(checkpoint), D.load_split(settings())["dev"]
    by_size = {}
    for e in eps:
        by_size.setdefault(len(facts()[e.key]["colours"]), []).append(e)                                                 # (three things in a small maze, six in a large one)
    z = []
    for seed in (1, 2):
        z.append([sit(parts, group[a:a + 8], seed) for group in by_size.values() for a in range(0, len(group), 8)])
    z = [{k: np.concatenate([q[k] for q in s]) for k in s[0]} for s in z]
    np.savez_compressed(OUT / "examine.npz", **{f"{k}_{i}": v for i, s in enumerate(z) for k, v in s.items()})
    out = table(z)
    (OUT / "examine.json").write_text(json.dumps(out, indent=1) + "\n")
    for name, r in out.items():
        show = lambda q, by=100: f"{by * q[0]:6.2f} [{by * q[1]:.2f}, {by * q[2]:.2f}]"
        print(f"{name:50s} right {show(r['right'])}%" + (f"   nats {show(r['nats'], 1)}   lost with another maze's memories {show(r['memory'])} points" if "nats" in r else "") + f"   ({r['right'][3]} moments)")


if __name__ == "__main__":
    TR.pin_kernels()
    torch.cuda.set_per_process_memory_fraction(.868)
    main(*sys.argv[1:])
