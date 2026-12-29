"""Additional episodes aside from the placement development walks.
Never accesses FINAL, never selects a snapshot in training.
"""

import sys
import contextlib
from unittest.mock import patch
import numpy as np
import lagged
import instrument
import expected as E
import combined as data
import torch
from functools import lru_cache
from expected import judge as J


SUBSET = np.setdiff1d(np.arange(len(data.panel)), data.INDEX)


@lru_cache(None)
def other():
    tracks = np.stack([data.drift.maze(i)[0] for i in SUBSET])
    tracks[..., 2] = np.unwrap(tracks[..., 2], axis=1)
    return {"pose": torch.from_numpy(tracks)}


def list_episodes(cfg):
    table = {(e.shard, e.slot): e for e in J.R.D.load_split(cfg)["dev"]}
    rows = [table[tuple(map(int, J.panel[i]))] for i in J.INDEX]
    assert len(rows) == J.N and all(e.T == 1000 for e in rows)
    return rows


@contextlib.contextmanager
def extra():
    with (
        patch.object(data, "INDEX", SUBSET),
        patch.object(data, "N", len(SUBSET)),
        patch.object(J, "INDEX", SUBSET),
        patch.object(J, "N", len(SUBSET)),
        patch.object(J, "records", other),
        patch.object(J, "episodes", list_episodes),
    ):
        yield


def trial(name, label, kind):
    use = (
        E.installed
        if name in ("instrument", "expected")
        else lagged.installed
        if name == "lagged"
        else contextlib.nullcontext
    )
    if name in ("later", "shadow"):
        import scale, after

        @contextlib.contextmanager
        def use():
            with scale.use("cue"), patch.object(scale, "CAL", after.CAL):
                yield

    if name == "online":
        import online

        def use():
            return online.active("cue")

    if name == "slope":
        import one_view

        @contextlib.contextmanager
        def use():
            with one_view.scale.use("cue"), one_view.use():
                yield

        name = "pilot"
        label = "slope" + label
    if name == "joint":
        import refine

        @contextlib.contextmanager
        def use():
            with refine.scale.use("cue"), refine.optical():
                yield

        name = "pilot"
        label = "joint" + label
    if name == "laggedinfo":
        import event

        use = event.sensitive()
        name = "lagged"
        label = "info" + label
    if name in ("scaled", "fixed"):
        import scale

        kind_mode = "cue" if name == "scaled" else "fixed"

        def use():
            return scale.use(kind_mode)

        name = "pilot"
        label = kind_mode + label
    with use(), extra(), instrument.rename(name, label):
        states = J.motions()
        if kind == "primary":
            options = J.TESTS
        elif kind == "context":
            options = ["clean", "intact"]
        elif kind == "middle":
            states = (states[0], states[0] * 0.5 + states[1] * 0.5)
            options = ["count", "intact"]
        elif kind == "change":
            a, b = states
            turns = np.arange(b.shape[1]) % 500
            # Two contexts switch at 250,500,750. No information about
            # strength, time or episode class is given to the learner.
            states = (a, np.where((turns < 250)[None, :, None], a, b))
            options = ["count", "intact"]
        elif kind == "blind":
            options = ["intact", "clean"]
        else:
            raise ValueError()
        with contextlib.ExitStack() as mods:
            if kind == "blind":
                if name == "lagged":
                    mods.enter_context(patch.object(lagged.Delayed, "neutral", True))
                else:
                    mods.enter_context(patch.object(E.Expected, "blind", True))
            mods.enter_context(patch.object(J, "motions", lambda: states))
            J.run(name, options)


def score(label):
    with extra():
        # The full grader, including the original surface oracle. Use 36
        # small and 36 large instead of the primary twelve of each.
        import inspect, textwrap

        body = textwrap.dedent(inspect.getsource(J.report))
        assert body.count("np.arange(12)") == 1 and body.count("np.arange(12, 24)") == 1
        table = dict(vars(J))
        exec(
            body.replace("np.arange(12)", "np.arange(36)").replace("np.arange(12, 24)", "np.arange(36, 72)"),
            table,
        )
        table["report"](label)


def check():
    with extra():
        rows, edges, *_ = J.eligible()
        assert len(np.unique(edges)) == 7489
        u, f = J.motions()
        x = list_episodes(J.R.configuration())
        assert len(x) == 72
        for start in (0, 240, 920):
            ids = np.arange(len(x))
            J.actual(J.package(x, ids)(start), f, u, ids, start)
        print(len(x), len(np.unique(edges)), "consistent sensor tuples")


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "check":
        check()
    elif mode == "score":
        score(sys.argv[2])
    elif mode == "test":
        trial(*sys.argv[2:])
    else:
        raise ValueError()
