"""AP1.6 read on the 96 held-out mazes of the pictures' judge (../20261225_grown_together/judge.py), which nobody learned from. Nothing is trained. What has a mark, and what is only looked at: PLAN.md.

    G="bash ../20261226_query_speed/run.sh gpu maze ../20261227_ap16_mazes/read.py"
    $G pictures CHECKPOINT OUT.npz [MAZES]     # judge.read: what it no longer sees, redrawn, with its memory and without
    $G rewards CHECKPOINT OUT.npz [MAZES]      # judge.foresee: the next reward, with its own memory, another maze's, none
    $G rounds CHECKPOINT OUT.npz [MAZES]       # what each of Mamba's rounds is worth, and whether a later one follows up on what came back before it
    .venv/bin/python read.py contacts OUT.npz  # the reward foreseen at the first touches of the recorded walks, from what `rewards` saved
    .venv/bin/python read.py table OUT.npz     # the rounds, from what `rounds` saved
December's agent is read by the same judge with its own package: ../20261225_grown_together/run.sh maze judge.py read|foresee CHECKPOINT OUT.npz; then judge.py compare|rules NEW OLD.

In `rounds`, Mamba lives each maze several times side by side, over one record and one memory; only what its rounds may find changes:
    without round R           that round finds nothing
    round 1 alone             the later two find nothing: Mamba as it was before AP1.6
    deaf                      every round finds what it finds, but asks what it would have asked had nothing ever come back: more questions, and no follow-up
    no echoes                 the memory of this maze as it would be had Mamba recalled nothing while it lived it: each moment files Mamba's state, which holds what it had just recalled
    another maze's memory     the memory of another held-out maze, of the same age
    none                      no round finds anything
What that costs: the next reward, foretold; and the next picture, in colours, since the denoiser hears what Mamba believes.
"""
import contextlib, sys, time
from pathlib import Path

from base import D, M, TR, torch                                         # (first: it puts AP1.6's package in its place)
import numpy as np
import judge as J

CASES = {"as it is": (), "without round 1": (0,), "without round 2": (1,), "without round 3": (2,), "round 1 alone": (1, 2), "deaf": (), "no echoes": (), "another maze's memory": (), "none": (0, 1, 2)}
DEAF, PLAIN, OTHER, NONE = (list(CASES).index(k) for k in ("deaf", "no echoes", "another maze's memory", "none"))
P, FRAMES = J.P, 8                                                       # pictures per maze: those with the most places out of view for 65 steps or more
RAW = Path.home() / ".cache/saccade_runs/20261223_maze_judge/raw"


@contextlib.contextmanager
def cases(mind):
    """The streams of a batch are the cases, in their order: what each one's rounds may find, and the questions of the deaf one, which are those of the one that never finds anything."""
    ask, quiet = mind.ask, torch.tensor([[k in out for k in range(len(mind.layers))] for out in CASES.values()], device=J.DEV)

    def unheard(_, x, y):
        y = tuple(z.clone() for z in y)
        for z in y:
            z[DEAF] = z[NONE]
        return y
    hooks = [q.register_forward_hook(unheard) for q in mind.question]
    mind.ask = lambda p, key, what, born, now, gone, k: ask(p, key, what, born, now, gone | quiet[:, k, None], k)
    try:
        yield
    finally:
        del mind.ask
        for h in hooks:
            h.remove()


@contextlib.contextmanager
def silent(mind):
    """No round finds anything."""
    ask = mind.ask
    mind.ask = lambda p, key, what, born, now, gone, k: ask(p, key, what, born, now, torch.ones_like(gone), k)
    try:
        yield
    finally:
        del mind.ask


def relive(model, c, embs, own, plain, other):
    """A maze lived again by Mamba alone, once per case, asking memories that are already written (train.live, without the writing) -> the belief before each frame [cases, L, W], and how the first case's
    rounds asked, over the second half of the maze [rounds, numbers of asked()]."""
    mind, n, L, dev = model.belief.recollection, len(CASES), embs.shape[1], embs.device
    wide, whose = lambda x: x.expand(n, *x.shape[1:]), torch.tensor([{PLAIN: 1, OTHER: 2}.get(i, 0) for i in range(n)], device=dev)
    carry, before, last, said = model.belief.initial(n, dev), [], None, []
    with cases(mind):
        for a in range(0, L, 64):
            s, new, past = slice(a, min(a + 64, L)), wide(c["first"][:, a:a + 64]), [mind.past(st, t=P + a) for st in (own, plain, other)]
            past = M.Past(*(torch.cat([getattr(q, k) for q in past])[whose] for k in ("key", "what", "born", "now")))
            x = model.belief.tokens(wide(embs[:, s]), *(wide(c[k][:, s]) for k in ("reward", "terminated", "action", "felt")))
            mind.tally = [] if a >= L // 2 else None
            y, carry = model.belief(x, (*carry[:-1], past), new.long().cumsum(1).repeat_interleave(2, 1), fresh=wide(torch.arange(s.start, s.stop, device=dev)[None] == 0))
            said += [asked(mind, mind.tally)] if mind.tally else []
            mind.tally = None
            last = torch.zeros_like(y[:, :1]) if last is None else last
            before.append(torch.cat([last, y[:, 1::2][:, :-1]], 1) * (~new)[..., None])
            last = y[:, -1:]
    return torch.cat(before, 1), np.mean(said, 0)


def asked(mind, tally):
    """Round by round, for the case that is as it is: moments blended, weight of the best one and of "nothing"; how much of its weight lies on the moments that round 1 weighed too; how far
    hearing has turned the question, as a share of its length; then each field's share."""
    out, first, part, f = [], None, mind.question[0].part, mind.fields[0]
    for y, count, recent, none, w in tally:
        w = w[0].float()                                                 # [T, heads, rows]
        p = w / w.sum(-1, keepdim=True).clamp(min=1e-9)
        q, share = (y * count[..., part]).float(), count[0].float() / count[0].float().sum(-1, keepdim=True).clamp(min=1e-9)
        whole = p.mean(1)
        first = whole if first is None else first
        field = share.mean((0, 1)).unflatten(0, (-1, f.views)).sum(-1)[:len(f.moments)]
        out.append(torch.cat([torch.stack([(-(p * p.clamp(min=1e-12).log()).sum(-1)).mean().exp(), p.amax(-1).mean(), (1 - w.sum(-1)).mean(), torch.minimum(whole, first).sum(-1).mean(),
                                           ((q[0] - q[NONE]).norm(dim=-1) / q[NONE].norm(dim=-1).clamp(min=1e-9)).mean()]), field]).cpu().numpy())
    return np.stack(out)


@torch.no_grad()
def rounds(model, cfg, out, few=None):
    split, embs, tic = D.load_split(cfg), [], time.time()
    panel, embed, gifts, pictures, looks = J.Panel(split), model.belief.percept_embed, [], [], []
    model.belief.percept_embed = lambda *a: embs.append(embed(*a)) or embs[-1]
    half = len(panel.worlds) // 2
    with TR.autocast(J.DEV, cfg):
        reader = J.Reader(model, cfg, split["monitor"])
        embs.clear()
        for n in np.linspace(0, half - 1, min(half, int(few or 2 * half) // 2)).astype(int):
            two, lives = (n, n + half), []
            for i in two:
                seed = [0, panel.worlds[i][0].shard, panel.worlds[i][0].slot]
                w, st = J.life(model, cfg, panel.worlds[i], seed)
                e = torch.cat(embs, 1)
                with silent(model.belief.recollection):
                    plain = J.life(model, cfg, panel.worlds[i], seed, notes=False)[1]
                lives.append((w, st, plain, e))
                embs.clear()
            for (w, st, plain, e), other, i in zip(lives, (lives[1][1], lives[0][1]), two):
                c, (times, kind) = w["c"], panel.frames(i)
                before, said = relive(model, c, e, st, plain, other)
                moved = float((before[0].float() - w["before"][0].float()).norm() / w["before"].float().norm())
                assert moved < .02, f"lived again as it was, its beliefs move by {moved:.1e} of their length"
                looks.append(np.concatenate([np.full((len(said), 1), i), np.arange(len(said))[:, None], said], 1))
                r, L = c["reward"][0], len(c["reward"][0])
                got = [model.outcome.reward_logp(model.outcome.features(b, None), r) for b in before]
                gifts.append(torch.stack([torch.full((L,), i, device=J.DEV), torch.arange(L, device=J.DEV), r, *got], 1)[1:].float().cpu().numpy())
                for j in np.sort(np.argsort(-np.isin(kind, (1, 4)).sum(1), kind="stable")[:FRAMES]):
                    t, on = int(times[j]), kind[j] >= 0
                    true, v = J.coarse(c["frames"][0, t]), w["P"].v[0, t].float()
                    off = [(reader(J.draw(model, cfg, dict(w, before=b[None]), st, t, none=False)[0], v) - true).square().mean(-1).mean(0) for b in before]
                    pictures.append(np.concatenate([np.stack([np.full(81, i), np.full(81, t), kind[j]], 1), torch.stack(off, 1).float().cpu().numpy()], 1)[on].astype(np.float32))
            print(f"mazes {len(looks)}, {time.time() - tic:.0f} s; lived again as it was: {moved:.1e}", flush=True)
    names = ["blended", "best", "nothing", "as round 1", "turned"] + list(model.denoiser.place.fields.moments)
    np.savez_compressed(out, gifts=np.concatenate(gifts), pictures=np.concatenate(pictures), looks=np.concatenate(looks), names=list(CASES), numbers=names)
    table(out)


def mean(v, maze, draws=4000):
    """The mean, and its 95% interval over whole mazes."""
    ids, inv = np.unique(maze, return_inverse=True)
    s, c = np.bincount(inv, v), np.bincount(inv)
    i = np.random.default_rng(0).integers(len(ids), size=(draws, len(ids)))
    return s.sum() / c.sum(), *np.percentile(s[i].sum(1) / c[i].sum(1), [2.5, 97.5])


def table(path):
    z = np.load(path)
    g, d, names = z["gifts"], z["pictures"], [str(n) for n in z["names"]]
    kinds = [(k, n) for k, n in enumerate(J.KINDS) if (d[:, 2] == k).sum() >= 50]
    print(f"{path}: {len(np.unique(g[:, 0]))} mazes\n{'':24s}{'the next reward costs (thousandths of a nat)':>46s}   the next picture's error, times that of the agent as it is")
    print(f"{'':24s}{'':46s}" + "".join(f"{n:>26s}" for _, n in kinds))
    for i, name in enumerate(names):
        costs = "{:+.2f} [{:+.2f}, {:+.2f}]".format(*(1000 * x for x in mean(g[:, 3] - g[:, 3 + i], g[:, 0])))
        if i == 0:
            costs = "its loss {:.2f} [{:.2f}, {:.2f}]".format(*(1000 * x for x in mean(-g[:, 3], g[:, 0])))
        each = []
        for k, _ in kinds:
            r = d[d[:, 2] == k]
            m = r[:, 0].astype(int)
            each.append("{:.3f} [{:.3f}, {:.3f}]".format(*J.ratio(np.bincount(m, r[:, 3 + i], 200), np.bincount(m, r[:, 3], 200))) if i else f"error {r[:, 3].mean():.4f}")
        print(f"{name:24s}{costs:>46s}" + "".join(f"{x:>26s}" for x in each))
    q = z["looks"]
    print("\nHow each round asks, over the second half of a maze:\n" + f"{'':10s}" + "".join(f"{str(n):>12s}" for n in z["numbers"]))
    for k in np.unique(q[:, 1]):
        print(f"round {int(k) + 1:<4d}" + "".join(f"{x:12.3f}" for x in q[q[:, 1] == k, 2:].mean(0)))


def contacts(path):
    """At the first touch of a thing the game pays if it's the one asked for (../20261222_maze_3d/instruction.py: a touch that goes on never pays). Here only the touches of the recorded walks."""
    p, r = {k: v for k, v in np.load(J.PANEL).items() if k == "mazes" or k.startswith("count_")}, np.load(path)["rows"]
    said = {(int(m), int(t)): (pay, logp) for m, t, pay, logp in r[:, [0, 1, 2, 4]]}
    on = np.flatnonzero(p["count_touched"] >= 0)
    rows = {"the thing asked for": [], "another thing": []}
    for i in on:
        m, t, thing = (int(p[f"count_{k}"][i]) for k in ("maze", "t", "touched"))
        g, j = p["mazes"][m]
        walk = facts(g, j)
        if (m, t + 1) in said and walk[0][t] == p["count_action"][i] and not (t and walk[1][t - 1] >> thing & 1):
            asked = thing == int(p["count_prompt"][i])
            pay, logp = said[m, t + 1]
            assert (pay > 0) == asked, (m, t, pay)
            rows["the thing asked for" if asked else "another thing"].append((m, np.exp(logp) if asked else 1 - np.exp(logp)))
    for name, x in rows.items():
        m, v = np.array(x).T
        print(f"first touch of {name:22s}{len(v):5d}   the reward foreseen: " + "{:.4f} [{:.4f}, {:.4f}]".format(*mean(v, m.astype(int))))


def facts(g, j, kept={}):
    """The commands of a recorded walk, and what it touches at each step, as bits."""
    if (g, j) not in kept:
        with np.load(RAW / f"raw-{g:05d}.npz") as z:
            kept[g, j] = z[f"{j}_action"], z[f"{j}_touched"].astype(int)
    return kept[g, j]


def load(path):
    ck = torch.load(path, weights_only=False, map_location="cpu", mmap=True)
    model = M.M0(ck["cfg"]).to(J.DEV).eval().requires_grad_(False)
    model.load_state_dict(ck["model"])
    return model, ck["cfg"]


if __name__ == "__main__":
    what, *args = sys.argv[1:]
    if what == "rounds":
        rounds(*load(args[0]), *args[1:])
    else:
        {"pictures": J.read, "rewards": J.foresee, "contacts": contacts, "table": table}[what](*args)
