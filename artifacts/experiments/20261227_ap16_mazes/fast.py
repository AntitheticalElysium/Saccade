"""AP1.6 as it runs: run.py's training, with Codex's newest speed-ups (20261228_maze_clock: the same step in fewer and larger pieces of work) and the plan's rule for stopping early. launch.sh starts this file.
run.py, card.py and base.py stay as Codex reviewed them, because its check of the package insists on it. They get their new names from here.

    bash ../20261226_query_speed/run.sh gpu maze ../20261227_ap16_mazes/fast.py restart | price | rehearse        # the checks on the card
"""
import json, os, sys, time
from argparse import Namespace
from contextlib import nullcontext
from pathlib import Path

import numpy as np

from base import D, FAST, HERE, M, ROOT, TR, configuration, install, torch      # (first: it chooses the package)
import card, run

sys.path.insert(0, str(HERE.parent / "20261228_maze_clock"))
from validated import SCORE, chosen, mark, pin, stable

DECEMBER, LIMIT = ROOT / "artifacts/saccade_ap1_maze/p1_world1/log.jsonl", 1.15
WHOLE = (1, 2, 5)                                                         # checkpoints kept whole, about 0.5 GB each: a fine-tune can also start from a younger agent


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
            kept = folder / f"whole_{len(against):02d}.pt"
            if len(against) in WHOLE and not kept.exists():
                os.link(folder / "latest.pt", kept)                      # (the next save replaces latest.pt, and leaves this one)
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
    for stage, warm, count in (("short", 8, 16), ("long", 4, 8)):
        cfg, length, force = phase(stage)
        with stable.use():
            got = measure.time_arm(cfg, Namespace(profile=False, name="price", seed=1, warm=warm, actual=True, stage=stage), SCORE, warm + count, length, force)
        card.note(f"price_{length}", {k: float(got[k]) for k in ("mean", "median", "stdev", "peak", "rss")} | {"updates": count})
        torch.cuda.empty_cache()


if __name__ == "__main__":
    ours(run), ours(card)
    card.__file__ = str(Path(__file__).resolve())                        # its restart check starts "itself" anew: this file
    what = sys.argv[1] if len(sys.argv) > 1 else "train"
    if what == "rehearse":                                               # the launch as it will be, in a folder of its own, with a checkpoint after every third update and small panels. Started a
        run.HERE, whole, real = HERE / "run/rehearsal", TR.p1, run.configuration      # second time, it goes on from there, and the rule must stop it: a new-born agent is far behind December's
        run.BASE = run.HERE / "world1"
        run.HERE.mkdir(parents=True, exist_ok=True)
        (run.HERE / "decision.json").write_text(json.dumps(dict(ready=True, mode=FAST)))

        def small(mode):
            cfg = real(mode)
            cfg["p1"]["checkpoint_every_fraction"], cfg["p1"]["monitor"]["windows"] = 3 * 1024 / cfg["p1"]["frames"], 256
            cfg["fixation"]["predictive_eye"].update(label_after_frames=0, label_interval=1024, bootstrap_sites=32, bootstrap_steps=24)
            cfg["fixation"]["predictive_eye"]["release"].update(windows=8, draws=2)
            return cfg
        run.configuration, TR.p1 = small, lambda *a: whole(*a, updates=8 if (run.BASE / "latest.pt").exists() else 4, log_every=1)
    if what in ("train", "rehearse"):
        watch(run.BASE)
        try:
            run.run()
        except Behind as why:
            print("AP1.6 stopped by the plan's rule:", why, time.strftime("%F %T"), flush=True)
    elif what == "short":
        card.install = lambda mode: nullcontext()
        with chosen():                                                   # switched on before card.short copies the trainer: its copy would keep the plain losses (so it did on 28 December)
            card.short(Path(sys.argv[2]), int(sys.argv[3]))
    else:
        {"restart": card.restart, "price": price}[what]()
