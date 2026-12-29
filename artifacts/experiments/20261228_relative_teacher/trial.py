"""One guarded task at a time. Use the same joint camera pilot and a different instrument.
The stages can be run separately. TRAIN and DEV never overlap."""

from pathlib import Path
import sys, json, time
from contextlib import contextmanager, nullcontext
from unittest.mock import patch
import gc
import numpy as np
import torch

base = Path(__file__).resolve().parent
sys.path.insert(0, str(base.parent / "20261228_maze_clock"))
import quiet

if __name__ == "__main__":
    quiet.start()
sys.path.insert(0, str(base))
import sensors as T
from sensors import ROOT, LAB, W, R, S, pilot
import scale, support, stable, pool, crossed, one_view, cross, refine
from cross import J


def fit(kind, stop=1024):
    assert 0 < stop <= 1024
    pre = T.signature(ROOT / "sensors.py")

    def signature():
        source = {
            **pilot.hashes(),
            "stream": pre,
            "routine": T.signature(Path(__file__)),
            "guard": T.signature(Path(stable.__file__)),
            "pool": T.signature(Path(pool.__file__)),
            "derivatives": T.signature(Path(stable.ordered.__file__)),
            "instrument": kind,
        }
        if kind == "command":
            source["perceptual_motion"] = T.signature(T.PRIOR)
        return source

    train = R.variants.replacement(
        pilot.run,
        [
            ('("pilot", "smoke")', '("odometer","command")'),
            (
                '            st = book["store"]',
                '            if i%16==0: gc.collect()\n            st = book["store"]',
            ),
        ],
        hashes=signature,
        HERE=ROOT,
        LAB=LAB,
        gc=gc,
    )
    R.check()
    with T.use(kind), stable.use(), pool.shared():
        train(kind, stop)
    print("world", kind, stop, flush=True)


def safe(data, near, reference, ids, at):
    # All paths in this routine are episode measurements. The last step at
    # the end of the window is padded, not a new zero-speed observation.
    c = {k: v.copy() for k, v in data.items()}
    assert c["frames"].shape[-1] == 3 and not c["position"][..., :-3].any()
    ts = c["ts"].clip(0, 1000)
    u = reference[ids[:, None], ts]
    gap = np.abs(c["felt"][..., :3] - u)
    assert np.max(gap[c["valid"]]) < 0.0001
    c["felt"][..., :3] = near[ids[:, None], ts] * c["valid"][..., None]
    c["position"].fill(0)
    return c


def locations(kind):
    return (
        LAB / (kind + ".pt"),
        LAB / (kind + "-fit.npz"),
        ROOT / (kind + "_likelihood.json"),
        ROOT / (kind + "_slope.json"),
    )


def calibrate(kind):
    src, features, cal, _ = locations(kind)
    assert src.exists() and not cal.exists()
    start = time.monotonic()
    with (
        T.use(kind),
        scale.use("off"),
        patch.object(J, "actual", safe),
        patch.object(scale, "SOURCE", src),
        patch.object(scale, "TRAIN", features),
        patch.object(scale, "CAL", cal),
    ):
        if not features.exists():
            R.variants.replacement(scale.prepare, [("[1024:1120]", "[400:496]")])()
        scale.fit()
    print("fit", kind, round(time.monotonic() - start, 2), flush=True)


def estimate(kind):
    """Reuse the earlier fit on the same windows with only this arm's own steps."""
    import during

    src, features, cal, target = locations(kind)
    assert not target.exists()

    def verify():
        return torch.load(src, weights_only=False, mmap=True, map_location="cpu"), dict(
            ancestor=T.signature(src)
        )

    class panel:
        pass

    panel.verify = verify
    panel.LAB = LAB
    panel.CAL = cal
    method = R.variants.replacement(
        during.estimate,
        [('after.LAB / "pre_896.npz"', "input_file")],
        input_file=features,
        after=panel,
        CAL=target,
    )
    with T.use(kind):
        method()


@contextmanager
def evaluation(kind, second, quality):
    assert quality == "own" or (quality == "external" and kind == "odometer")
    src, _, cal, coef = locations(kind)
    spec = json.loads(coef.read_text())
    assert spec["learner"] == T.signature(src)
    name = kind + ("-physical" if quality == "external" else "-native") + ("72" if second else "")
    assert J.N == 24
    with T.use(kind), cross.extra() if second else nullcontext():
        eps = J.episodes(R.configuration())
        observed = np.stack([T.measured(e, kind).numpy() for e in eps])
        if quality == "external":
            # The physical perturbation test continues to use the exact
            # recorded instrument only as a clean reference in its own arm.
            exact, drifting = J.motions()
            read = (exact, drifting)
            assert np.abs(exact - observed).max() > 0.001
        else:
            read = (observed, observed)

        def apply(raw, which, ignored, b, t):
            return safe(raw, which, observed, b, t)

        class Alias:
            def __truediv__(self, key):
                if key == kind + ".pt":
                    return src
                assert key.startswith(kind + "-") and key.endswith(".npz")
                return LAB / (name + key[len(kind) :])

        with (
            patch.object(J, "ROOT", Alias()),
            patch.object(J, "motions", lambda: read),
            patch.object(J, "actual", apply),
            patch.object(scale, "CAL", cal),
            patch.object(one_view, "solution", lambda: spec["line"]),
            support.use(),
        ):
            # one_view.use uses a source substitution of refine.optical().
            # The old trial file is never a coefficient source in this arm.
            yield name


def replay(kind, group, quality):
    assert group in ("first", "second")
    with evaluation(kind, group == "second", quality) as label:
        print("episodes", label, J.N, flush=True)
        J.run(kind, ["count", "clean_count"] if quality == "external" else ["count"])
        with one_view.use():
            J.run(kind, ["intact", "clean"] if quality == "external" else ["intact"])
            with patch.object(S, "prepare", crossed.borrow(S.prepare)):
                J.run(kind, ["foreign"])


if __name__ == "__main__":
    op, kind, *rest = sys.argv[1:]
    assert kind in T.KINDS
    if op == "train":
        fit(kind, *map(int, rest))
    elif op == "replay":
        replay(kind, *rest)
    elif op == "calibrate":
        calibrate(kind)
    elif op == "estimate":
        estimate(kind)
    else:
        raise ValueError(op)
