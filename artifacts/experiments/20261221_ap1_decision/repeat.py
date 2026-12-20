"""AP1 only, repeat the matched direct/endpoint comparison changing just the training order."""

import sys, gc
from pathlib import Path

base = Path(__file__).resolve().parent
sys.path.insert(0, str(base.parent / "20261220_aw1_campaign"))
import net, adapt, continue_world as C, evaluate as E, analysis as A
from net import np, torch, DEV

# agent.RUN deliberately stays bound to the read-only 9219 initial heads.
net.ROOT = A.ROOT = base
A.RUN = E.RUN = C.RUN = adapt.RUN = base / "run"


def new_stream(a):
    d = a.cfg["data"]
    eps = a.split["train"]
    a.streams = C.D.Streams(
        eps, a.bs, a.P, seed=841904, targets_offsets=C.D.frame_offsets(eps), sensor=a.cfg["memory"]["sensor"]
    )
    a.cache.zero_()
    a.record.zero_()
    a.carry = a.m.belief.initial(a.bs, DEV)
    a.place = a.m.denoiser.place.empty(a.bs, a.P, DEV)


arms = ("direct", "endpoint")


def fit(tag):
    assert tag in arms
    net.setup()
    adapt.fresh = new_stream
    a = adapt.build(tag)
    assert not a.bodies and a.start == 15625
    C.run(a, 256, 64, 4, 25)


def test():
    net.setup()
    for w in arms:
        m, b, _, n = E.load("live_" + w, DEV)
        assert n == 256 and not b
        eps, info = E.worlds(m)
        for tag in arms:
            temp, _, eye, _ = E.load("live_" + tag, DEV)
            del temp
            E.histories(w + "_" + tag, m, b, eye, eps, info, n)
            del eye
            gc.collect()
            torch.cuda.empty_cache()
        del m
        gc.collect()


def grade():
    x = {}
    master = None
    for w in arms:
        for h in arms:
            k = w + "_" + h
            d = A.gather("samples_" + k)
            if master is None:
                master = d
            for j in ("rows", "legal", "label", "site_twin", "mask", "dead", "reward"):
                assert np.array_equal(master[j], d[j]), j
            x[k] = A.factual(d, None)
    for a in arms:
        for name, keys in [("world", [a + "_" + h for h in arms]), ("eye", [w + "_" + a for w in arms])]:
            x[name + "_" + a] = {l: (x[keys[0]][l] + x[keys[1]][l]) / 2 for l in x[keys[0]]}
    A.judge(
        x,
        [
            ("direct_direct", "endpoint_endpoint"),
            ("world_direct", "world_endpoint"),
            ("eye_direct", "eye_endpoint"),
        ],
        "retest",
        master["rows"],
    )


if __name__ == "__main__":
    arg = sys.argv[1]
    if arg in arms:
        fit(arg)
    elif arg == "test":
        test()
        grade()
    else:
        grade()
