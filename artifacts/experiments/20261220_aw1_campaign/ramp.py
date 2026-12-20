"""Only the new eye's initial mix coefficient changes. Separate checkpoints and outcome files."""

from net import torch, RUN, DEV, setup, np, save
from adapt import Active, Continuation, run
import sys


def train(tag):
    assert tag in ["01", "11"]
    setup()
    base = RUN / "motors/latest.pt"
    a = Continuation("ramp_" + tag, ["revise"], base=base)
    a.eye = Active(a, tag, True)
    if a.step == 0:
        a.eye.head.share.zero_()
    else:
        assert float(a.eye.head.share) == min(1.0, a.step / 32)
    print("initial", tag, a.step, float(a.eye.head.share), flush=True)
    run(a, 256, 64, 4, 25)


def report():
    import analysis as A
    import json

    name = lambda k: ("ramp_" if k.endswith("1") else "live_") + k
    pairs = [("11", "00"), ("11", "10"), ("11", "01"), ("10", "00"), ("01", "00"), ("11", "10", "01", "00")]
    keylist = ("11", "00", "10", "01")

    def one(f):
        return json.loads((A.ROOT / (f + ".json")).read_text())["steps"][0]

    before = one("live_00")
    diffs = {}
    for f in [name(k) for k in keylist] + ["live_11", "live_01"]:
        row = one(f)
        diffs[f] = {
            u: float(row[u] - before[u])
            for u in ("peakprob", "drawprob", "g1", "reward", "cont", "tsp", "world_grad", "effect_rms")
        }
        if f not in ("live_11", "live_01"):
            for u in ("peakprob", "drawprob", "g1", "reward", "cont", "tsp"):
                assert abs(diffs[f][u]) < 2e-6, (f, u, diffs[f])
    save("packet_one", diffs)
    for kind in ("samples", "games"):

        def grade(f):
            v = A.gather(kind + "_" + f + ("_revise" if kind == "games" else ""))
            if not keys:
                keys.append(v["rows"])
            assert np.array_equal(keys[0], v["rows"])
            return A.trajectories(v) if kind == "games" else A.factual(v, "revise")

        keys = []
        table = {k: grade(name(k)) for k in keylist}
        A.judge(table, pairs, "ramp_" + kind, keys[0])
        alt = {k: table[k] for k in ("11", "01")}
        for k in ("11", "01"):
            alt["old" + k] = grade("live_" + k)
        A.judge(alt, [("11", "old11"), ("01", "old01")], "perturb_" + kind, keys[0])


if __name__ == "__main__":
    if sys.argv[1] == "report":
        report()
    else:
        train(sys.argv[1])
