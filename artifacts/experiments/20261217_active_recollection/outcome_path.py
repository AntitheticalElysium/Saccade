"""Factorial perturbations of prior outcome at fixed physical layout and options."""

from .core import torch, np, log, write, save, se, mod, LAST, load
from .scenario import read
from .forks import CUTS
import math

sweep = mod(LAST + "sweep")
FIELDS = [["b"], ["rec"], ["p", "g", "v", "fix"], ["store", "old_time"]]
NAMES = ["belief", "record", "present", "archive"]


@torch.no_grad()
def start():
    d, x = read()
    e = x["ep"]
    j = np.arange(len(e))
    k = (x["key"] ^ 2) * 3 + x["cut"]
    f = x["paired"]
    share = x["same"] & x["same"][k]
    np.testing.assert_array_equal(x["cue"], x["cue"][k])
    np.testing.assert_array_equal(x["action"], x["action"][k])
    for field in ["fix", "past", "t"]:
        np.testing.assert_array_equal(d[field], d[field][k])
    z = dict(index=torch.arange(len(e)), plans=torch.tensor(x["action"]))
    y = x["y"]
    role = x["previous"]
    affected = np.ptp(y, 1) > 0.2
    win = y.argmax(1)
    ok = share & affected & affected[k] & (win != win[k])
    both = ok & ok[f] & (win != win[f])
    ref = load("route_votes")
    arms = []
    heads = [sweep.rebuild("store:forecast_detach", s, "p", "cpu") for s in sweep.SEEDS]
    for mask in range(16):
        vals = {**d}
        for q, g in enumerate(FIELDS):
            if mask & (1 << q):
                for field in g:
                    vals[field] = vals[field][k]
        r = np.stack([sweep.predict(net, vals, z, bs=128)[0].numpy() for net in heads])
        if mask == 0:
            np.testing.assert_allclose(r, ref["p_store_full"], atol=1.0e-6)
        arms.append(r)
    a = np.stack(arms)
    np.testing.assert_allclose(a[-1], a[0][:, k], atol=1.0e-6)
    sel = a.argmax(-1)
    ret = y[j, sel].mean(1)
    margin = ((a[..., 0] - a[..., 1]) * (1 - 2 * win)).mean(1)
    save("switches", pred=a, switched=k, aligned=both, share=share)
    out = {}
    for h, t in enumerate(CUTS):
        paired = both & (x["cut"] == h)
        used = share & (x["cut"] == h)
        common = paired & (role == 0) & (j < f)
        good = sel == win
        allfour = (good & good[:, :, f] & good[:, :, k] & good[:, :, k[f]]).mean(1)
        row = dict(
            allfour=se(e, allfour[0], common),
            chance=se(e, ret[0], used, y.mean(1)),
            changed=se(e, ret[0], used, ret[-1]),
            correct=se(e, good[0].mean(0), paired),
            other_correct=se(e, good[-1].mean(0), paired),
        )
        for v, key in [(ret, "pay"), (margin, "margin")]:
            effects = []
            for q, name in enumerate(NAMES):
                jbit = 1 << q
                effect = np.zeros(len(e))
                for id_ in range(16):
                    if id_ & jbit:
                        continue
                    weight = 1 / (4 * math.comb(3, id_.bit_count()))
                    effect += weight * (v[id_] - v[id_ | jbit])
                effects.append(effect)
                row[key + "_" + name] = dict(
                    shapley=se(e, effect, paired),
                    swap=se(e, v[0], paired, v[jbit]),
                    only=se(e, v[15 - jbit], paired, v[15]),
                )
            np.testing.assert_allclose(sum(effects), v[0] - v[15], atol=1e-6)
        out[t] = row
        log(t, row["allfour"], [(k, round(row["pay_" + k]["shapley"]["mean"], 5)) for k in NAMES])
    write("outcome_path", out)


if __name__ == "__main__":
    start()
