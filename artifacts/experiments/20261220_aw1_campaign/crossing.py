"""A2 intervention on the fitted selector and the fitted physical world separately."""

from analysis import gather, judge, factual, np, ROOT, RUN
from net import DEV, setup, torch
import evaluate as E
import gc, sys
from types import MethodType

arms = ("direct", "endpoint", "late")


def equal(self, logits, first, mixture=0.8, motor_weight=0.25):
    return torch.full_like(logits[:, :, 0], 1 / 49)


def key(d, k):
    return "live_" + d if k == d else f"switch_{d}_{k}"


def replay():
    setup()
    for d in arms:
        m, body, eye, stamp = E.load("live_" + d, DEV)
        assert not body and stamp == 256
        eps, info = E.worlds(m)
        for k in [*arms, "uniform"]:
            if k == d:
                continue
            _world, _body, h, _stamp = E.load("live_" + ("endpoint" if k == "uniform" else k), DEV)
            assert not h.base and not h.factor and _stamp == stamp
            del _world, _body
            if k == "uniform":
                h.dist = MethodType(equal, h)
            E.histories(key(d, k), m, body, h, eps, info, stamp)
            del h
            gc.collect()
            torch.cuda.empty_cache()
        del m, body, eye
        gc.collect()
        torch.cuda.empty_cache()


def report():
    table = {}
    master = gather("samples_live_direct")
    tape = None
    for d in arms:
        for k in [*arms, "uniform"]:
            s = gather("samples_" + key(d, k))
            for field in ["rows", "legal", "label", "reward", "site_twin", "dead"]:
                np.testing.assert_array_equal(s[field], master[field])
            if k == "uniform":
                where = s["conf"][:, :, 3]
                if tape is not None:
                    np.testing.assert_array_equal(tape, where)
                tape = where
                np.testing.assert_allclose(s["conf"][:, :, 2], 1 / 49, atol=1.0e-6, rtol=0)
            table[d + "_" + k] = factual(s, None)

    def avg(*names):
        return {k: np.mean([table[n][k] for n in names], axis=0) for k in table[names[0]]}

    for d in arms:
        table["head_" + d] = avg(*(k + "_" + d for k in arms))
        table["world_" + d] = avg(*(d + "_" + k for k in arms))
        if d != "late":
            table["switch_head_" + d] = avg(*(k + "_" + d for k in arms[:2]))
            table["switch_world_" + d] = avg(*(d + "_" + k for k in arms[:2]))
    for metric in ("visual", "outcome", "death", "changed"):
        a = table["direct_direct"][metric] - table["endpoint_endpoint"][metric]
        b = table["switch_head_direct"][metric] - table["switch_head_endpoint"][metric]
        c = table["switch_world_direct"][metric] - table["switch_world_endpoint"][metric]
        np.testing.assert_allclose(a, b + c, rtol=0, atol=1.0e-11)
    pairs = [(p + "direct", p + "endpoint") for p in ["head_", "world_", "switch_head_", "switch_world_"]] + [
        ("head_direct", "head_late"),
        ("direct_uniform", "endpoint_uniform"),
        ("direct_uniform", "late_uniform"),
    ]
    judge(table, pairs, "crossed", master["rows"])


if __name__ == "__main__":
    if "report" not in sys.argv:
        replay()
    report()
