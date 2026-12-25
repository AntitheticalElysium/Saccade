"""Hold world and motor together. Swap the intent-free policy to localize log-score differences."""

from analysis import gather, judge, factual, np
from net import DEV, setup, torch
import evaluate as E
from temperature_only import warm
from types import MethodType
import gc, sys

candidate = "ramp_01"
baselines = ["warm_00", "live_00"]


def key(world, eye):
    return world if eye == world else f"transport_{world}_{eye}"


def replay():
    setup()
    for b in baselines:
        for w, h in ((candidate, b), (b, candidate)):
            m, body, _, stamp = E.load(w, DEV)
            tmp, tb, eye, other_stamp = E.load(h, DEV)
            assert not eye.b3 and stamp == other_stamp == 256
            del tmp, tb, _
            if h == "warm_00":
                eye.dist = MethodType(warm, eye)
            eps, info = E.worlds(m)
            E.histories(key(w, h), m, body, eye, eps, info, stamp)
            del m, body, eye
            gc.collect()
            torch.cuda.empty_cache()


def report():
    ref = gather("samples_" + candidate)
    for b in baselines:
        table = {}
        for label, w, h in [
            ("own", candidate, candidate),
            ("baseline", b, b),
            ("eye_only", b, candidate),
            ("world_only", candidate, b),
        ]:
            q = gather("samples_" + key(w, h))
            for f in ("site_twin", "label", "mask", "rows", "dead", "reward"):
                np.testing.assert_array_equal(ref[f], q[f])
            table[label] = factual(q, "revise")
        avg = lambda a, b: {k: (table[a][k] + table[b][k]) / 2 for k in table[a]}
        table["with_eye"] = avg("own", "eye_only")
        table["without_eye"] = avg("baseline", "world_only")
        table["with_world"] = avg("own", "world_only")
        table["without_world"] = avg("baseline", "eye_only")
        pairs = [
            ("own", "baseline"),
            ("eye_only", "baseline"),
            ("own", "world_only"),
            ("with_eye", "without_eye"),
            ("with_world", "without_world"),
        ]
        judge(table, pairs, "transport_" + b, ref["rows"])


if __name__ == "__main__":
    if "report" not in sys.argv:
        replay()
    report()
