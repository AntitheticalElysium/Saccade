"""AP1.6 as it runs: run.py's training, with Codex's newest speed-ups (20261228_maze_clock: the same step in fewer and larger pieces of work) and the plan's rule for stopping early. launch.sh starts this file.
run.py, card.py and base.py stay as Codex reviewed them, because its check of the package insists on it. They get their new names from here.

    bash ../20261226_query_speed/run.sh gpu maze ../20261227_ap16_mazes/fast.py restart | price        # the checks on the card
"""
import json, sys, time
from argparse import Namespace
from pathlib import Path

import numpy as np

from base import BASE, D, FAST, HERE, M, ROOT, TR, configuration, install, torch      # (first: it chooses the package)
import card, run

sys.path.insert(0, str(HERE.parent / "20261228_maze_clock"))
from validated import SCORE, chosen, mark, pin, stable

DECEMBER, LIMIT = ROOT / "artifacts/saccade_ap1_maze/p1_world1/log.jsonl", 1.15


def ours(program):
    program.configuration, program.provenance, program.install = lambda mode=FAST: mark(configuration(mode)), pin, lambda mode: chosen()


def levels(log):
    return [r["monitor"]["g1"] for r in map(json.loads, Path(log).read_text().splitlines()) if "monitor" in r]


class Behind(Exception):
    """The training's own monitor is over 15% above December's at two checkpoints in a row (PLAN.md)."""


def watch(folder):
    """The rule is read when the next games are drawn: by then the checkpoint and its reading are both on the disk. Started again after such a stop, the training goes on to its next checkpoint."""
    draw, read, fresh = D.Streams.next, TR.monitor, []

    def monitor(*a, **k):
        fresh.append(True)
        return read(*a, **k)

    def following(self, steps):
        if fresh:
            fresh.clear()
            against = [a / b for a, b in zip(levels(folder / "log.jsonl"), levels(DECEMBER))]
            print("monitor against December's:", *(f"{x:.3f}" for x in against), flush=True)
            if len(against) > 1 and min(against[-2:]) > LIMIT:
                raise Behind(f"{against[-2]:.3f} and {against[-1]:.3f} of December's")
        return draw(self, steps)
    TR.monitor, D.Streams.next = monitor, following


def price():
    """Seconds per update in the two phases that take most of the time, measured as Codex measured them (the eye in use, taught as often as in the training), with the ordered derivative on, which its forecast hadn't."""
    import measure
    from runtime import phase
    measure.OUT = HERE / "run"
    measure.OUT.mkdir(exist_ok=True)
    torch.cuda.set_per_process_memory_fraction(.868)
    for stage, warm, count in (("short", 8, 16), ("long", 6, 12)):
        cfg, length, force = phase(stage)
        with stable.use():
            got = measure.time_arm(cfg, Namespace(profile=False, name="price", seed=1, warm=warm, actual=True, stage=stage), SCORE, warm + count, length, force)
        card.note(f"price_{length}", {k: float(got[k]) for k in ("mean", "median", "stdev", "peak", "rss")} | {"updates": count})
        torch.cuda.empty_cache()


if __name__ == "__main__":
    ours(run), ours(card)
    card.__file__ = str(Path(__file__).resolve())                        # its restart check starts "itself" anew: this file
    what = sys.argv[1] if len(sys.argv) > 1 else "train"
    if what == "train":
        watch(BASE)
        try:
            run.run()
        except Behind as why:
            print("AP1.6 stopped by the plan's rule:", why, time.strftime("%F %T"), flush=True)
    elif what == "short":
        card.short(Path(sys.argv[2]), int(sys.argv[3]))
    else:
        {"restart": card.restart, "price": price}[what]()
