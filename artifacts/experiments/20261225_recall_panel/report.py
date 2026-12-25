"""The panel's readings as tables. Every interval: 95%, whole worlds drawn again.
    PYTHONPATH=$PWD:$PWD/../../.. ../../../.venv/bin/python -P report.py TABLE[:SPLIT[,NET]] ...        (WORLDS=maze: that world alone)"""
import os, sys

import numpy as np
import torch

import gather as G
from panel import BLENDS, COLUMNS, MIXED, NEAR, PARTS, SAME, STEPS, SUBSETS, WANTS

DICE, FORM = 2000, "displaced-rare"
WORLDS, NETS = tuple(os.environ.get("WORLDS", "craftax maze").split()), ("trained", "untrained")


class Reading:
    """One panel file: per question, what each cue recalled."""

    def __init__(self, world, net="trained", split="judge", form=FORM):
        z = torch.load(G.OUT / f"panel-{world}-{net}-{split}-{form}.pt")
        self.weights = {k: w.cpu().numpy() for k, w in z.pop("weights").items()}
        self.z, self.world = {k: v.numpy() for k, v in z.items()}, z["world"].numpy()
        self.names = np.unique(self.world)
        self.draw = np.random.default_rng(0).integers(len(self.names), size=(DICE, len(self.names)))

    def mean(self, x, on=None):
        """Mean over questions (nan and not `on` left out), with its interval: (mean, low, high)."""
        x, on = np.asarray(x, float), np.ones(len(self.world), bool) if on is None else on
        on = on & ~np.isnan(x)
        i = np.searchsorted(self.names, self.world[on])
        a, b = np.bincount(i, x[on], len(self.names)), np.bincount(i, minlength=len(self.names))
        lo, hi = np.percentile(a[self.draw].sum(1) / b[self.draw].sum(1).clip(1), [2.5, 97.5])
        return a.sum() / max(b.sum(), 1), lo, hi

    def close(self, cue, part, minus=None, on=None):
        x = self.z[cue][:, COLUMNS.index(part)]
        return self.mean(x if minus is None else x - self.z[minus][:, COLUMNS.index(part)], on)

    def had(self, what):
        return self.z["cover"] >= SAME if what == "things" else self.z["nearest"] <= NEAR

    def hit(self, cue, what, minus=None, on=True):
        """Of the times it had really seen half of this (been here) before on another visit: how often the recalled moment is such a one (%)."""
        return self.close(cue, "same " + what, minus, self.had(what) & on)

    def follow(self, cue, event):
        """How often the event followed the recalled moment (%), when it follows now, and when it doesn't."""
        now, x = self.z["follows"][:, ("good", "bad").index(event)], 100. * self.z[cue][:, COLUMNS.index(event)]
        return self.mean(x, now == 1), self.mean(x, now == 0), self.lift(x, now)

    def lift(self, x, now):
        """The difference between the two, with its interval."""
        s = []
        for on in (now == 1, now == 0):
            on = on & ~np.isnan(x)
            i = np.searchsorted(self.names, self.world[on])
            a, b = np.bincount(i, x[on], len(self.names)), np.bincount(i, minlength=len(self.names))
            s.append(np.r_[a.sum() / max(b.sum(), 1), a[self.draw].sum(1) / b[self.draw].sum(1).clip(1)])
        d = s[0] - s[1]
        return d[0], *np.percentile(d[1:], [2.5, 97.5])

    def tells(self, x, yes, no):
        """How often x is higher where `yes` than where `no` (0.5: it can't tell them apart). Pairs within a world."""
        out = []
        for n in self.names:
            a, b = x[yes & (self.world == n)], x[no & (self.world == n)]
            if len(a) and len(b):
                out.append((n, len(a) * len(b), ((a[:, None] > b).sum() + .5 * (a[:, None] == b).sum())))
        out = np.array(out, float)
        w = np.random.default_rng(0).integers(len(out), size=(DICE, len(out)))
        lo, hi = np.percentile(out[w, 2].sum(1) / out[w, 1].sum(1), [2.5, 97.5])
        return out[:, 2].sum() / out[:, 1].sum(), lo, hi


show = lambda m, sign="", d=0: f"{m[0]:{sign}.{d}f} [{m[1]:{sign}.{d}f}, {m[2]:{sign}.{d}f}]"
ONE = ("sight", "small sight", "sight*", "read sight", "true sight", "felt", "place", "rough", "command", "belief", "inner")


def marks(split="judge", net="trained"):
    """The claims of PLAN.md at their marks, as differences between two readings of the same questions."""
    print(marks.__doc__)
    for w in WORLDS:
        r = Reading(w, net, split)
        now, good = r.z["follows"][:, 0], lambda c: 100. * r.z[c][:, COLUMNS.index("good")]
        ok = ~np.isnan(good("belief"))

        def better(x, y):
            """How much more often x tells when something good comes than y does."""
            out = []
            for n in r.names:
                p, q = ok & (r.world == n) & (now == 1), ok & (r.world == n) & (now == 0)
                if p.any() and q.any():
                    out.append((p.sum() * q.sum(), *(((v[p][:, None] > v[q]).sum() + .5 * (v[p][:, None] == v[q]).sum()) for v in (x, y))))
            o = np.array(out, float)
            t = lambda i: (o[i, 1] - o[i, 2]).sum(-1) / o[i, 0].sum(-1)
            return t(np.arange(len(o))), *np.percentile(t(np.random.default_rng(0).integers(len(o), size=(DICE, len(o)))), [2.5, 97.5])
        hit = lambda a, b, what="things", on=True: show(r.hit(a, what, b, on=on), "+", 1)
        print(f"\n{w}, {net}: {len(r.world)} questions, {len(r.names)} worlds")
        print(f"  A  the same event: sight - belief {hit('sight', 'belief')}; belief - its moments of the same ages {hit('belief', 'belief|ages')}")
        for c in ("sight", "felt", "belief", "inner"):
            a, b = r.lift(good(c), now), r.lift(good(c + "|elsewhere"), now)
            print(f"     something good, foretold by {c:7s} this past {show(a, '+', 1)}, another world's {show(b, '+', 1)}: {100 * b[0] / a[0]:.0f}% of it")
        says = r.z["belief says"]
        print(f"  B  the belief itself - the best one it recalls {show(better(says, good('belief')), '+', 3)}; - a blend of them (x4) {show(better(says, good('belief x4')), '+', 3)}")
        print(f"  C  what the belief recalls: a blend (x4) - the best one {show(better(good('belief x4'), good('belief')), '+', 3)}; the event sight and a rough place find: a blend (x1) - the best one {hit('sight*+rough x1', 'sight*+rough')}")
        print(f"  D  the learned view - plain likeness {hit('sight*', 'sight')}" + (f"; when every true return was in another light {hit('sight*', 'sight', on=r.z['light gap'] >= .4)}; - names read from the looks {hit('sight*', 'read sight')}" if w == "craftax" else ""))
        print(f"  F  sight and a rough place - sight: same things {hit('sight*+rough', 'sight*')}, same place {hit('sight*+rough', 'sight*', 'place')}; all five parts alike - sight {hit('sight+felt+rough+command+belief', 'sight')}")
        print(f"     the place known exactly: place {show(r.hit('place', 'things'))}, with sight {show(r.hit('sight+place', 'things'))}, the difference {hit('sight+place', 'place')}")


@torch.no_grad()
def form(world):
    """How to compare two sights, chosen on the monitor worlds: hits on the same things, and on the same place, with the look of what is in view as the only cue.
    Run it with ./run.sh WORLD report.py form:WORLD"""
    print(form.__doc__)
    import panel as P
    pasts, got = G.load(world, "trained", "monitor"), {}
    stats = P.Stats(pasts)
    for n, x in enumerate(pasts):
        q = P.question(x, stats, world, n, every=2)
        if q is None:
            continue
        x, t, d, ok, _ = q
        cells = P.codes(x, stats)["cells"]
        for f in ("aligned", "anywhere", "displaced", "aligned-rare", "anywhere-rare", "displaced-rare"):
            i = P.best(P.sights(cells[t], cells, t, f), ok)[1][:, None]
            for k, right in (("things", d["things"] <= 1 - SAME), ("place", d["place"] <= NEAR)):
                got.setdefault((f, k), []).append(right.gather(1, i)[(right & ok).any(1), 0].float())
    for f in dict.fromkeys(f for f, _ in got):
        print(f"{world:8s} {f:16s}" + "   ".join(f"{k} {100 * torch.cat(got[f, k]).mean():.1f}" for k in ("things", "place")))


def core(split="judge", *nets):
    """1. Each part as the only cue. Closeness to the present, part by part, of the moment it recalls (50: a memory at random; 100: none closer). In brackets: the same
    recalled moments dealt to other questions / other moments of the same ages. Then plain hits."""
    print(core.__doc__)
    for w in WORLDS:
        for net in nets or NETS:
            r = Reading(w, net, split)
            print(f"\n{w}, {net}: {len(r.world)} questions, {len(r.names)} worlds. It had seen half of this before on another visit in {100 * r.had('things').mean():.0f}%, been here in {100 * r.had('place').mean():.0f}%")
            print(f"{'cue':18s}" + "".join(f"{p:>16s}" for p in PARTS) + f"{'hits: things':>20s}{'same ages':>10s}{'hits: place':>20s}")
            for c in (*ONE, *(f"belief*{p}" for p in PARTS[:4]), *(f"inner*{p}" for p in PARTS[:4]), "random", "newest", "true things", "true place", "true state", "true hidden"):
                if c not in r.z:
                    continue
                cell = lambda p: f"{r.close(c, p)[0]:.0f}" + (f" ({r.close(c + '|dealt', p)[0]:.0f}/{r.close(c + '|ages', p)[0]:.0f})" if c + "|dealt" in r.z else "")
                print(f"{c:18s}" + "".join(f"{cell(p):>16s}" for p in PARTS) + f"{show(r.hit(c, 'things')):>20s}{r.hit(c + '|ages', 'things')[0] if c + '|ages' in r.z else np.nan:10.0f}{show(r.hit(c, 'place')):>20s}")
            print(f"{'(the best it had)':18s}" + "".join(f"{np.nanmean(r.z['ceiling'][:, i]):16.0f}" for i in range(6)))


def follows(split="judge", *nets):
    """2. What followed, 8 steps on. How often something good (bad) followed the recalled moment, when it follows now / when it doesn't; [the difference]."""
    print(follows.__doc__)
    for w in WORLDS:
        for net in nets or ("trained",):
            r = Reading(w, net, split)
            for e in ("good", "bad")[:2 if w == "craftax" else 1]:
                print(f"\n{w}, {net}: something {e} follows {100 * np.nanmean(r.z['follows'][:, ('good', 'bad').index(e)]):.1f}% of the moments")
                for c in (*ONE, "sight+felt", "sight+felt+belief", "sight+felt+place+command+belief", "newest", "random", "true things", "true state"):
                    if c not in r.z:
                        continue
                    a, b, d = r.follow(c, e)
                    other = r.follow(c + "|elsewhere", e)[2] if c + "|elsewhere" in r.z else None
                    dealt = r.follow(c + "|dealt", e)[2] if c + "|dealt" in r.z else None
                    print(f"  {c:34s}{a[0]:5.1f} / {b[0]:4.1f}  [{show(d, '+', 1)}]" + (f"   dealt: [{show(dealt, '+', 1)}]" if dealt else "") + (f"   another world's past: [{show(other, '+', 1)}]" if other else ""))


def elsewhere(split="judge", net="trained"):
    """2b. The same cue asked of this past, and of another world's past: closeness, and [what only this past could give]."""
    print(elsewhere.__doc__)
    for w in WORLDS:
        r = Reading(w, net, split)
        print(f"\n{w}, {net}")
        for c in ("sight", "felt", "belief", "inner", "sight+felt", "sight+felt+belief"):
            print(f"  {c:20s}" + "".join(f"{p:>9s} {r.close(c, p)[0]:.0f} / {r.close(c + '|elsewhere', p)[0]:.0f} [{show(r.close(c, p, c + '|elsewhere'), '+')}]" for p in ("state", "hidden", "path")))


def subsets(split="judge", net="trained"):
    """3. Every combination of the present's parts, each counting the same, the place known roughly (within 4 units, 30 degrees): hits, then closeness on things, place,
    state, hidden past."""
    print(subsets.__doc__)
    for w in WORLDS:
        r = Reading(w, net, split)
        rows = [n.replace("place", "rough") for n in ("+".join(c) for c in SUBSETS)] + ["sight*", "sight*+rough"]
        table = {c: (r.hit(c, "things"), r.hit(c, "place"), *(r.close(c, p) for p in PARTS[:4])) for c in rows}
        print(f"\n{w}, {net}")
        for c, t in sorted(table.items(), key=lambda z: -z[1][0][0]):
            print(f"  {c:36s}{show(t[0]):>16s}{show(t[1]):>16s}  " + "".join(f"{v[0]:6.0f}" for v in t[2:]))


def mixes(split="judge", net="trained"):
    """3b. What one is after decides which parts should count. For each want, how good the recalled moment is in that respect (closeness; for "good", how much more often
    something good followed it when something good comes now): from its best single part (chosen on the monitor worlds), from all parts alike, from the one mix that
    serves all wants best, and from its own mix; then what the own mix loses without each part (points; only where the interval leaves out zero)."""
    print(mixes.__doc__)
    single = dict(zip(MIXED, ("sight*", "rough", "felt", "command", "belief", "inner", "newest")))
    for w in WORLDS:
        r, m = Reading(w, net, split), Reading(w, net, "monitor")

        def score(z, c, k, minus=None):
            if k != "good":
                return z.close(c, k, minus)
            now, x = z.z["follows"][:, 0], 100. * z.z[c][:, COLUMNS.index("good")]
            return z.lift(x if minus is None else x - 100. * z.z[minus][:, COLUMNS.index("good")], now)
        print(f"\n{w}, {net}{'':14s}{'best single part':>30s}{'all alike':>20s}{'one mix for all':>20s}{'its own mix':>20s}{'own - one for all':>20s}   it can't do without")
        for k in WANTS:
            top = max(single.values(), key=lambda c: score(m, c, k)[0])
            lost = {p: score(r, f"mix: {k}", k, f"mix: {k} without {p}") for p in MIXED}
            print(f"  {k:26s}" + f"{top + ' ' + show(score(r, top, k)):>30s}" + "".join(f"{show(v):>20s}" for v in (score(r, "sight+felt+rough+command+belief", k), score(r, "mix: everything", k), score(r, f"mix: {k}", k)))
                  + f"{show(score(r, f'mix: {k}', k, 'mix: everything'), '+', 1):>20s}   " + ", ".join(f"{p} {v[0]:.1f}" for p, v in sorted(lost.items(), key=lambda z: -z[1][0]) if v[1] > 0))
        print("  the one past moment closest in all four respects together (truth): " + "   ".join(f"{k} {show(score(r, 'true everything', k))}" for k in WANTS[:4]))
        print("  weights (their direction): " + "  ".join(MIXED))
        for k in (*WANTS, "everything"):
            print(f"    {k:12s}" + "".join(f"{v:8.2f}" for v in r.weights[k]))


def kinds(split="judge", *nets):
    """Which moment, or what kind of moment? For each cue: hits on the same things (which), and what kind: how much more often something good followed what it recalls when
    something good comes now than when not (points), in this past, dealt to other questions, in another world's past, where nothing is the same moment, and what only
    this past gives. Last: how often what it brings back is higher when something good comes than when not (0.5: no telling), in this past and in another's. address:
    Mamba's own memory of situations as it reads today, a blend of everything."""
    print(kinds.__doc__)
    for w in WORLDS:
        for net in nets or NETS:
            r = Reading(w, net, split)
            now, good = r.z["follows"][:, 0], lambda c: 100. * r.z[c][:, COLUMNS.index("good")]
            print(f"\n{w}, {net}: chance {show(r.hit('random', 'things'))} hits{'':8s}{'hits':>12s}{'good: this past':>22s}{'dealt':>18s}{'another world':>18s}{'only this past':>18s}{'told apart':>20s}")
            for c in ("sight", "small sight", "sight*", "place", "felt", "belief", "inner", "address"):
                other = c + "|elsewhere" if c + "|elsewhere" in r.z else None
                ok = ~np.isnan(good(c)) & (~np.isnan(good(other)) if other else True)
                tell = lambda k: r.tells(good(k), ok & (now == 1), ok & (now == 0))
                print(f"  {c:36s}{show(r.hit(c, 'things')) if c != 'address' else '-':>16s}{show(r.lift(good(c), now), '+'):>18s}{show(r.lift(good(c + '|dealt'), now), '+') if c != 'address' else '-':>18s}"
                      + (f"{show(r.lift(good(other), now), '+'):>18s}{show(r.lift(good(c) - good(other), now), '+'):>18s}" if other else " " * 36) + f"{show(tell(c), d=2):>20s}" + (f" / {tell(other)[0]:.2f}" if other else ""))


def foretells(split="judge", *nets):
    """What comes back, and from whose past? How often what is brought back is higher when something good (bad) comes within 8 steps than when not, among the moments of
    one world, so that a world where more happens gives nothing away (0.5: no telling). In this past / in another world's. Last: the belief itself, without any memory."""
    print(foretells.__doc__)
    for w in WORLDS:
        for net in nets or NETS:
            r = Reading(w, net, split)
            for e in ("good", "bad")[:2 if w == "craftax" else 1]:
                now, of = r.z["follows"][:, ("good", "bad").index(e)], lambda c: r.z[c][:, COLUMNS.index(e)]
                tell = lambda x: show(r.tells(x, (now == 1) & ~np.isnan(x), (now == 0) & ~np.isnan(x)), d=2)
                print(f"\n{w}, {net}: something {e}")
                for c in ("sight", "sight*+rough", "place", "felt", "belief", "belief x4", "inner", "address"):
                    print(f"  {c:16s}{tell(of(c)):>20s}" + (f"  / {tell(of(c + '|elsewhere'))}" if c + "|elsewhere" in r.z else ""))
                if e == "good":
                    print(f"  the belief itself{tell(r.z['belief says']):>19s}")


def says(split="judge", *nets):
    """Without any memory: how often the belief itself, read by the best linear reading, is higher when something good comes within 8 steps than when not (0.5: no telling);
    then what the moment recalled by the belief tells, and by sight and a rough place."""
    print(says.__doc__)
    for w in WORLDS:
        for net in nets or NETS:
            r = Reading(w, net, split)
            now = r.z["follows"][:, 0]
            good = lambda c: r.z[c][:, COLUMNS.index("good")]
            print(f"{w}, {net}: the belief itself {show(r.tells(r.z['belief says'], now == 1, now == 0), d=2)}"
                  + "".join(f"   recalled by {c} {show(r.tells(good(c), now == 1, (now == 0) & ~np.isnan(good(c))), d=2)}" for c in ("belief", "sight*+rough")))


def focus(split="judge", net="trained"):
    """One moment, or a blend? The same cue recalls its best moment, or an average of its past in which the more alike count more (x8: a few, x1: nearly all). What it
    tells of the moment: how often what it brings back is higher when something good comes than when not (0.5: no telling), in this past / in another world's; and which
    moment it is: the share of what it brings back that had half of this in view."""
    print(focus.__doc__)
    for w in WORLDS:
        r = Reading(w, net, split)
        now = r.z["follows"][:, 0]
        print(f"\n{w}, {net}{'':10s}" + "".join(f"{h:>26s}" for h in ("the best one", *(f"blend x{b:.0f}" for b in BLENDS[::-1]))))
        for c in ("belief", "sight*+rough"):
            names = [c, *(f"{c} x{b:.0f}" for b in BLENDS[::-1])]
            good = lambda k: r.z[k][:, COLUMNS.index("good")]
            tell = lambda k: r.tells(good(k), now == 1, (now == 0) & ~np.isnan(good(k)))
            cell = lambda k: show(tell(k), d=2) + (f" / {tell(k + '|elsewhere')[0]:.2f}" if k + "|elsewhere" in r.z else "")
            print(f"  {c + ': good':24s}" + "".join(f"{cell(k):>26s}" for k in names))
            print(f"  {c + ': same things':24s}" + "".join(f"{show(r.hit(k, 'things')):>26s}" for k in names))


def robust(split="judge", net="trained"):
    """The main hits again: with a quarter or three quarters of the present as the mark, and small and large mazes apart."""
    print(robust.__doc__)
    for w in WORLDS:
        r = Reading(w, net, split)
        print(f"\n{w}, {net}")
        for c in ("sight", "sight*", "read sight", "true sight", "belief", "inner", "sight*+rough"):
            if c not in r.z:
                continue
            print(f"  {c:14s}" + "   ".join(f"{int(100 * s)}% of it: {show(r.mean(100. * (r.z[c + '|cover'] >= s), r.z['cover'] >= s))}" for s in (.25, .5, .75))
                  + ("" if w == "craftax" else "   " + "   ".join(f"{n}: {show(r.hit(c, 'things', on=r.z['large'] == b))}" for n, b in (("small", False), ("large", True)))))


def attacks(split="monitor"):
    """The main readings with one choice changed (monitor worlds): hits on the same things, and good things foretold, in this past (in another world's)."""
    print(attacks.__doc__)
    for w in WORLDS:
        print(f"\n{w:40s}" + "".join(f"{c:>12s}" for c in ("chance", "sight", "sight*", "belief", "inner", "inner*things")) + "   good: " + "".join(f"{c:>12s}" for c in ("sight", "belief", "inner")))
        for name, net, how in (("as it is", "trained", FORM), ("returns 256 steps old or more", "trained", FORM + "-LAG=256"), ("half the numbers of what it carries", "trained", FORM + "-CARRIED=1024"),
                               ("each cell with its best partner", "trained", "anywhere-rare"), ("looks at random", "random-looks", FORM), ("untrained", "untrained", FORM),
                               ("untrained, other first weights", "untrained-1", FORM)):
            if not (G.OUT / f"panel-{w}-{net}-{split}-{how}.pt").exists():
                continue
            r = Reading(w, net, split, how)
            now = r.z["follows"][:, 0]
            lift = lambda c: r.lift(100. * r.z[c][:, COLUMNS.index("good")], now)[0]
            print(f"  {name:38s}" + "".join(f"{r.hit(c, 'things')[0]:12.0f}" for c in ("random", "sight", "sight*", "belief", "inner", "inner*things")) + "         "
                  + "".join(f"{lift(c):+6.0f} ({lift(c + '|elsewhere'):+.0f})".rjust(12) for c in ("sight", "belief", "inner")))


def enough(split="judge", net="trained"):
    """How much of a sight is enough: hits on things and place from one cell, 3 x 3, 5 x 5, the whole view. Then by how unlike the present its true returns are."""
    print(enough.__doc__)
    for w in WORLDS:
        r = Reading(w, net, split)
        print(f"\n{w}, {net}: " + "   ".join(f"{c.replace('sight', '').strip() or 'whole'}: {show(r.hit(c, 'things'))}, {show(r.hit(c, 'place'))}" for c in ("sight 1x1", "sight 3x3", "sight 5x5", "sight")))
        gap, cuts, what = (r.z["light gap"], ((0, .1), (.1, .4), (.4, 1.01)), "light") if w == "craftax" else (r.z["stand gap"], ((0, .5), (.5, 1), (1, 9)), "standpoint")
        for lo, hi in cuts:
            on = (gap >= lo) & (gap < hi)
            print(f"  most similar true return, {what} {lo} to {hi} apart ({(on & r.had('things')).sum()}): " + "   ".join(f"{c} {show(r.hit(c, 'things', on=on))}" for c in ("sight", "sight*", "read sight", "true sight", "belief", "inner") if c in r.z))
        if "read right" in r.z:
            print("  what a cell shows, read from its look: right in " + "   ".join(f"{show(r.mean(100. * r.z['read right'], (r.z['light'] >= lo) & (r.z['light'] < hi)))}% (light {lo} to {hi})" for lo, hi in ((.7, 1.01), (.3, .7), (0, .3))))


def knows(split="judge", net="trained"):
    """Does it know? How often the match is stronger (0.5: it can't tell): right or wrong: when the recall is a true one than when it is false, a true one being there to
    find; familiar or new: when half of this had been seen before than when less than a tenth had; and the same by how alike the two are, not by how much the best match
    stands out from the past."""
    print(knows.__doc__)
    for w in WORLDS:
        r = Reading(w, net, split)
        had, new = r.had("things"), r.z["cover"] < .1
        print(f"{w}, {net}: {100 * new.mean():.0f}% of the moments are new")
        for c in ("sight", "sight*", "belief", "inner", "rough", "sight*+rough", "sight+felt+rough+command+belief"):
            hit, top = r.z[c][:, COLUMNS.index("same things")] > 0, r.z[c + "|top"]
            print(f"  {c:36s}right or wrong {show(r.tells(top, had & hit, had & ~hit), d=2)}   familiar or new {show(r.tells(top, had, new), d=2)}"
                  + (f"   by raw likeness {show(r.tells(r.z[c + '|raw'], had, new), d=2)}" if c + "|raw" in r.z else ""))


def together(split="judge", net="trained"):
    """The brain's own test: do different parts of the present lead to the same past event? How often two cues, each on its own, recall moments of the same visit (16
    steps apart at most); in brackets, by chance: the same recalled moments, each cue's dealt to other questions of its world."""
    print(together.__doc__)
    cues = ("sight*", "place", "felt", "belief", "inner")
    for w in WORLDS:
        r = Reading(w, net, split)
        i = {c: r.z[c + "|index"].astype(int) for c in cues}
        dice, order = np.random.default_rng(0), np.arange(len(r.world))
        for n in r.names:
            m = np.flatnonzero(r.world == n)
            order[m] = dice.permutation(m)
        print(f"\n{w}, {net}" + "".join(f"{c:>22s}" for c in cues[1:]))
        for a in range(len(cues) - 1):
            cell = lambda x, y: f"{100 * r.mean(np.abs(i[x] - i[y]) <= 16)[0]:.0f}% ({100 * r.mean(np.abs(i[x] - i[y][order]) <= 16)[0]:.0f}%)"
            print(f"  {cues[a]:10s}" + "".join(f"{cell(cues[a], cues[b]) if b > a else '':>22s}" for b in range(1, len(cues))))


def forward(split="judge", net="trained"):
    """Followed forward: closeness of the two moments' futures, 0 to 32 steps on (things, place, state)."""
    print(forward.__doc__)
    for w in WORLDS:
        r = Reading(w, net, split)
        print(f"\n{w}, {net}: steps on" + "".join(f"{k:7d}" for k in STEPS))
        for c in ("true things", "sight*", "sight", "belief", "inner"):
            for i, p in enumerate(PARTS[:3]):
                print(f"  {c:12s}{p:8s}      " + "".join(f"{r.mean(r.z[c + '|ahead'][:, k, i], r.had('things'))[0]:7.0f}" for k in range(len(STEPS))))


def agree(split="judge", net="trained"):
    """When several past visits really fit, do they tell the same? Where the agent went over the next 8 steps (cells, metres)."""
    print(agree.__doc__)
    for w in WORLDS:
        r = Reading(w, net, split)
        v, many = r.z["rivals"], r.z["rivals"][:, 0] > 1
        print(f"{w}: a true return exists in {100 * (~np.isnan(v[:, 0])).mean():.0f}% of the questions, several in {100 * many.mean():.0f}% (median {np.nanmedian(v[many, 0]):.0f} visits). Where these went next: {show(r.mean(v[:, 1], many), d=1)} apart; "
              f"any two moments: {show(r.mean(v[:, 2], many), d=1)}")
        print("    error on where the agent goes next, several visits: " + "   ".join(f"{n} {show(r.mean(v[:, 3 + i], many), d=2)}" for i, n in enumerate(("newest visit", "most similar visit", "average of the visits", "average of the whole past"))))


if __name__ == "__main__":
    for name in [n for n in sys.argv[1:] if n not in ("craftax", "maze")]:       # NAME, NAME:SPLIT or NAME:SPLIT,NET (run.sh names its world first)
        name, _, rest = name.partition(":")
        globals()[name](*(rest.split(",") if rest else []))
