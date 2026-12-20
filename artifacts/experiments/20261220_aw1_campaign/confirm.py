"""Replicate the post hoc event signal on the disjoint second set of DEV game IDs."""

from net import setup, DEV, torch
import evaluate as E
import equal_eval as Q
import full_choice
from analysis import RUN, ROOT, save, gather, np
from events import report
import gc, sys


def replay():
    setup()
    old = E.order
    E.order = lambda eps: np.random.default_rng(17026).permutation(len(eps))[320:640]
    E.condition = full_choice.condition
    E.current = Q.override
    for k in ("ramp_01", "ramp_11"):
        m, b, eye, stamp = E.load(k, DEV)
        eps, info = E.worlds(m)
        assert stamp == 256 and not set(old(eps)) & set(E.order(eps))
        E.histories("confirmation_" + k, m, b, eye, eps, info, stamp)
        del m, b, eye
        gc.collect()
        torch.cuda.empty_cache()


def check():
    report("_second")
    d = np.load(ROOT / "events_second.npz")
    assert not set(d["ep"]) & set(np.load(ROOT / "events.npz")["ep"])
    np.testing.assert_array_equal(d["ep"], np.load(ROOT / "second_games.npz")["ep"])
    vA, vB = [gather("samples_confirmation_" + k) for k in ["ramp_01", "ramp_11"]]
    for field in ["rows", "site_twin", "mask", "site_expert", "label", "reward", "dead"]:
        np.testing.assert_array_equal(vA[field], vB[field])
    w = np.random.default_rng(158188).multinomial(320, np.full(320, 1 / 320), 10000)

    def f(pair):
        z = np.vstack([pair.sum(0), w @ pair])
        return z[:, 0] / z[:, 1]

    out = {}
    for arm in ["ramp_01", "ramp_11"]:
        scores = {}
        for metric in ["corr", "motor"]:
            changed = f(d[arm + "__change_" + metric])
            ordinary = f(d[arm + "__ordinary_" + metric])
            for name, values in [
                ("ordinary", ordinary),
                ("changed", changed),
                ("difference", changed - ordinary),
            ]:
                scores[name + "_" + metric] = [
                    values[0].item(),
                    *np.quantile(values[1:], [0.0125, 0.9875]).tolist(),
                ]
        out[arm] = scores
    out["passed"] = all(out["ramp_01"]["changed_" + k][1] > 0 for k in ["corr", "motor"])
    save("confirmation", out)
    print(out, flush=True)


if __name__ == "__main__":
    if "report" not in sys.argv:
        replay()
    check()
