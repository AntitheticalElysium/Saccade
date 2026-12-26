"""The askers' readings as tables. Intervals: 95%, whole worlds drawn again.    PYTHONPATH=../20261225_recall_panel:. ../../../.venv/bin/python -P table.py SPLIT"""
import sys

import numpy as np
import torch

from askers import GRIDS, KIND, OUT

DICE = 4000
WANT = {"what": "World: what stands there now?", "look": "World: how does it look now?", "found": "Motor: where is one of what I want?", "found, met before": "  the same, that need met before",
        "nearest": "Motor: where is the nearest?", "use": "Motor: what is this place good for?", "good": "Belief: is something good coming?", "bad": "Belief: is harm coming?",
        "wait": "Value: how long until it goes well?"}
RULES = {"what": "the newest sighting", "look": "the newest sighting", "found": "the newest look alike", "found, met before": "the newest look alike", "nearest": "the newest look alike"}
LIMIT = {"what": "the best sighting there is", "look": "the best sighting there is", "good": "the belief itself", "bad": "the belief itself", "wait": "the belief itself", "use": "the most there is"}


class Readings:
    def __init__(self, world, split):
        z = torch.load(OUT / f"askers-{world}-{split}.pt")
        self.best, self.got = z["best"], {r: {m: v.numpy() for m, v in d.items()} for r, d in z["got"].items() if r != "large"}
        self.large, self.world = z["got"]["large"].numpy(), world
        self.draw = np.random.default_rng(0).integers(len(self.large), size=(DICE, len(self.large)))

    def key(self, r, name):
        """A way of asking (both, outside, inside) as the mix chosen for that reading; other names as they are."""
        return self.best.get((r.split(", met")[0], name), name)

    def score(self, r, name, minus=None, only=None, of=None):
        """A reading, or how much better one is than another, in %: (value, low, high). of: the reading of the second, if it is another."""
        def pull(r, name):
            a = self.got[r][self.key(r, name)]
            a = a if only is None else a * only[:, None]
            return np.r_[a[:, 0].sum() / max(a[:, 1].sum(), 1), a[self.draw, 0].sum(1) / a[self.draw, 1].sum(1).clip(1)]
        v = 100 * (pull(r, name) - (0 if minus is None else pull(of or r, minus)))
        return v[0], *np.percentile(v[1:], [2.5, 97.5])

    def has(self, r, name):
        return r in self.got and self.key(r, name) in self.got[r]


show = lambda m, sign="": f"{m[0]:{sign}.0f} [{m[1]:{sign}.0f}, {m[2]:{sign}.0f}]"


def main(split):
    print("Every asker, one operation. In %. World, what: how often right; look: share of its variance recalled; motor: how often right; belief, value: how often two moments of one\n"
          "world are put in the right order (50: no telling). outside: only looks, spots, places, scenes and light may ask; inside: only needs, needs met and the belief; both: all.")
    for w in [w for w in ("craftax", "maze") if (OUT / f"askers-{w}-{split}.pt").exists()]:
        r = Readings(w, split)
        print(f"\n{w}, {split}: {len(r.large)} worlds\n{'':42s}" + "".join(f"{h:>18s}" for h in ("chance", "outside", "inside", "both", "both - outside", "both - inside", "a rule of its own", "the most there is")))
        for k, name in WANT.items():
            if k not in r.got or not r.got[k]:
                continue
            cell = lambda n, minus=None: show(r.score(k, n, minus), "+" if minus else "") if n and r.has(k, n) and (not minus or r.has(k, minus)) else "-"
            chance = "50" if k in ("good", "bad", "wait") else "0" if k == "look" else cell("chance")
            print(f"{name:42s}{chance:>18s}" + "".join(f"{cell(*a):>18s}" for a in (("outside",), ("inside",), ("both",), ("both", "outside"), ("both", "inside"), (RULES.get(k),), (LIMIT.get(k),))))
        for k, kind in KIND.items():
            if (k, "both") in r.best:
                print(f"    {k:8s}" + "; ".join(f"{arm}: " + ", ".join(f"{p} {v:g}" for p, v in zip(GRIDS[kind], r.best[k, arm]) if v) for arm in ("both", "outside", "inside") if (k, arm) in r.best))
        for k in ("good", "bad", "wait"):
            if (k, "with the belief") in r.best:
                print(f"  {WANT[k]:42s}the belief itself {show(r.score(k, 'the belief itself'))}; with what is recalled added {show(r.score(k + ', with the belief', r.best[k, 'with the belief']))}: "
                      + show(r.score(k + ", with the belief", r.best[k, "with the belief"], "the belief itself", of=k), "+") + f"   {r.best[k, 'with the belief']}")
        own = str(r.best["look", "both"])
        print("  Eye: where will I be surprised, among the cells of one view (50: no telling)? How long ago it was seen " + show(r.score("surprise", "how long ago")) + "; how strong the match is " + show(r.score("surprise", own + " + 0 spread"))
              + "; how much what comes back disagrees " + show(r.score("surprise", own + ": spread")) + "; both " + show(r.score("surprise", own + " + 1 spread")) + "; both - how long ago " + show(r.score("surprise", own + " + 1 spread", "how long ago"), "+"))
        if w == "craftax":
            m = r.best["what", "both"]
            print("  Newest first, or a weight on recency? A spot that once was different: recency weighed " + show(r.score("revised", m)) + ", newest first " + show(r.score("revised", "the newest sighting")) + ", all sightings alike "
                  + show(r.score("revised", "all sightings alike")) + "; weighed - newest first " + show(r.score("revised", m, "the newest sighting"), "+"))
        for k in ("found", "nearest"):
            if (k, "asked again") in r.best:
                m = r.best[k, "asked again"]
                print(f"  Motor, the answer asked again (what stands there now?), {k}: " + (show(r.score(k, m)) + "; again - once " + show(r.score(k, m, "both"), "+") + f"   ({m.split(', ')[-1]})" if isinstance(m, str) else "once is as good")
                      + "; trusting the second answer entirely " + show(r.score(k, f"{r.best[k, 'both']}, asked again x10.0")))
        if r.got.get("wait, heard"):
            m, k = r.best["found", "both"], "wait, heard"
            print("  Value, hearing the motor's answer (thing asked for, seen before, out of view): the belief itself " + show(r.score(k, "the belief itself")) + "; how far the spot recalled is " + show(r.score(k, m))
                  + "; together " + ", ".join(f"(x{b}) {show(r.score(k, f'{m} + {b} with the belief'))}" for b in (.1, .3, 1.0)) + "; together (x1) - the belief " + show(r.score(k, f"{m} + 1.0 with the belief", "the belief itself"), "+"))
        print("  All sightings of the spot alike, its look: " + show(r.score("look", "all sightings alike")))
        print("  The thing wanted, imagined: is the one recalled such a thing? " + "; ".join(f"{n} {show(r.score('right', n))}" for n in r.got["right"] if isinstance(n, str)))


if __name__ == "__main__":
    main(sys.argv[1])
