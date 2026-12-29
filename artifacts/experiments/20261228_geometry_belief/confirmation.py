"""One ordinary observed trajectory, seven independent questions before seeing the next frame."""

import sys, time, gc, json
import numpy as np, torch
from unittest.mock import patch
from pathlib import Path
import relative as R
from relative import W, N, T, L, A, K, S, HOME
from variants import replacement

ARMS = (*T.ARMS, "center", "linked")
ROOT = N.OUT / "confirm"
ROOT.mkdir(exist_ok=True)
HELD = [p for p in A.forecast.ORDER if p not in T.PILOT]
assert len(HELD) == len(set(HELD)) == 72 and not set(HELD) & set(T.PILOT)


class Seven(R.Geometry):
    def __init__(self, pack, fit, g, j):
        with patch.object(R, "ARMS", ARMS):
            super().__init__(pack, fit, g, j)

    def moves(self, t):
        d = self.deltas(t)
        return dict(**d, move=d["both"])


Seven.score = replacement(
    T.Queries.score,
    [
        ("shift = self.shifts(t)", "alternatives = self.moves(t)"),
        ('if name in ("both", "move"):', 'if name in ("both", "move", "linked", "center"):'),
        (" :2] = shift", " :2] = alternatives[name]"),
    ],
    ARMS=ARMS,
)


class SameInputs:
    def __init__(self, data, fit, g, j):
        self.base = T.Queries(data, fit, g, j)
        self.relative = R.Geometry(data, fit, g, j)
        self.seven = Seven(data, fit, g, j)
        self.gaps = []

    def score(self, *args, **kw):
        a = self.base.score(*args, **kw)
        b = self.relative.score(*args, **kw)
        joint = self.seven.score(*args, **kw)
        gap = [float((a - joint[:5]).abs().max()), float((b - joint[3:]).abs().max())]
        self.gaps.append(gap)
        assert max(gap) == 0.0
        return joint


@torch.no_grad()
def run(job):
    check = job == "check"
    with patch.object(N, "network", L.final_snapshot), patch.object(T, "names", L.names):
        parts, source = T.build(10)
    sig = dict(
        source=source,
        program=N.sha(Path(__file__)),
        rela=N.sha(Path(R.__file__)),
        net=N.sha(K.path("persistent-linked", W.TAPE)),
    )
    signature = json.dumps(sig, sort_keys=True)
    fit = A.model()
    todo = [(10, 0)] if check else [key for key in HELD if key[0] == int(job)]
    ts = time.monotonic()
    assert len(todo) == (1 if check else 18)
    print("start", job, source["eye"], len(todo), flush=True)
    for g, j in todo:
        times, labels = (np.array([16, 65, 132, 152]), None) if check else W.panel_pairs(g, j)
        for mode in ("poor",) if check else T.MOODS:
            dest = ROOT / f"{g}-{j}-{mode}.npz"
            if dest.exists() and not check:
                with np.load(dest) as f:
                    assert signature == str(f["header"]) and tuple(f["labels"]) == ARMS
                continue
            data = T.sensors(g, j, mode, 160 if check else 1001)
            assay = (SameInputs if check else Seven)(data, fit, g, j)
            start = time.monotonic()
            with S.active():
                out = T.play_book(data[1], parts, times, g * 24 + j + 419, assay)
            values = out["errors"]
            assert values.shape == (len(times), 7, 81) and np.isfinite(values).all()
            if check:
                inspect = dict(
                    signature=sig,
                    arms=ARMS,
                    steps=len(out["fix"]),
                    times=times.tolist(),
                    max_error=assay.gaps,
                )
                (HOME / "confirmation_check.json").write_text(json.dumps(inspect, indent=1) + "\n")
                print("matched", assay.gaps, flush=True)
            else:
                assert json.loads((HOME / "confirmation_check.json").read_text())["signature"] == sig
                with dest.with_suffix(".part").open("wb") as f:
                    np.savez(
                        f, **out, times=times, kind=labels, mode=mode, labels=ARMS, header=signature, g=g, j=j
                    )
                dest.with_suffix(".part").replace(dest)
            print(
                "written",
                g,
                j,
                mode,
                len(out["fix"]),
                round(time.monotonic() - start, 2),
                round(time.monotonic() - ts, 2),
                W.resident(),
                flush=True,
            )
            N.D.shard.cache_clear()
            gc.collect()


if __name__ == "__main__":
    assert sys.argv[1] in ("check", "2", "3", "4", "5")
    run(sys.argv[1])
