"""Calibrate CPU against native readings and report paired and grouped forecast contrasts in nats."""

from paired import D, load, estimate, np, dump, bootstrap, ci
from design import groups, meta
from sleep_events import donor_labels
import json


def show(v):
    return "%.3f [%.3f,%.3f]" % tuple(np.asarray(v) * 1000)


c = dict(np.load(D / "craftax_metadata.npz"))
wake = dict(np.load(D / "waking.npz"))
parameters = meta()
tm = c["clock"] + 1
late = tm >= 1265
tired = c["sleep"]
woke = wake["woke"]
target = c["reward"]
receiver = np.repeat(np.arange(len(target))[:, None], 2520, axis=1)
ids = receiver % 72
groupset = {
    "all": tm >= 0,
    "early": ~late,
    "late": late,
    "first64": tm < 65,
    "late_asleep": late & tired,
    "late_awake": late & ~tired,
    "late_recovery": late & (c["dhealth"] > 0),
    "late_harm": late & (c["dhealth"] < 0),
    "late_walk": late & ~tired & (c["action"] < 5),
    "late_inactive": late & (target == 0),
    "late_positive": late & (target > 0),
    "late_negative": late & (target < 0),
    "late_later_lives": late & (c["life"] > 0),
    "late_first_life": late & (c["life"] == 0),
    "late_hit": late & ~tired & (c["dhealth"] < 0),
    "late_uncapped": late & ~tired & (c["dhealth"] > 0) & (c["new_ach"] == 0),
    "sleep_beginning": tired & ~wake["had"],
    "sleep_again": tired & wake["had"],
    "sleep_once": wake["first"],
    "wake_paid_late": late & wake["first"],
    "woken_unpaid": wake["had"] & woke,
    "in_sleep_no_wake": tired & ~woke,
    "first_in_new_life": (c["life"] > 0) & (c["step"] < 64),
}


def native(k, old=False, blank=False):
    d = load("craftax", k, "blank" if blank else "rewards", old)
    if d is None:
        return None
    y = d["rows"].reshape(-1, 2520, d["rows"].shape[-1])
    y = y[np.argsort(y[:, 0, 0])]
    i = y[:, 0, 0].astype(int)
    np.testing.assert_array_equal(y[:, :, 1], tm[i])
    np.testing.assert_allclose(y[:, :, 2], target[i])
    np.testing.assert_array_equal(y[:, :, 3], c["death"][i])
    assert np.isfinite(y).all()
    return y[:, :, 4:].reshape(len(y), 2520, -1, 2).transpose(0, 2, 1, 3).astype(float), d["names"].tolist(), i


def stats(a, names, on, inds=ids):
    arr = [v[on] for v in a]
    return dict(n=on.sum(), worlds=len(np.unique(receiver[on])), **dict(zip(names, estimate(arr, inds[on]))))


def signed(d, n, mask, group):
    m = mask[group]
    ar = d[group]
    num = np.where(m, ar, 0).sum((1, 2))
    den = m.sum((1, 2))
    good = den > 0
    if not good.any():
        return {}
    num, den = num[good], den[good]
    w = bootstrap(len(den))
    signs = np.random.default_rng(146).choice([-1, 1], size=(30000, len(den)))
    p = (1 + int((np.abs(signs @ num) >= abs(num.sum()) - 1e-12).sum())) / (len(signs) + 1)
    return dict(
        n=int(den.sum()),
        groups=len(den),
        delta=ci((w @ num) / (w @ den)),
        unweighted=ci(w @ (num / den) / len(den)),
        p_flip=p,
        positive=int((num > 0).sum()),
    )


def paired_native(k):
    raw = native(k)
    if raw is None:
        return
    x = raw[0]
    y = native(k, True)[0]
    out = {}
    for step, obj in enumerate(("reward", "end")):
        v = x[:, :, :, step]
        b = y[:, 0, :, step]
        own, other, off = v.transpose(1, 0, 2)
        out[obj] = {
            tag: stats(
                [-own, -b, own - b, own - other, own - off, other - off],
                ["new", "old", "edge", "swap", "erase", "wrong_over_empty"],
                mask,
            )
            for tag, mask in groupset.items()
        }
    print("native", k, "new-old improvement,swap,empty")
    for n in ("first64", "late", "late_awake", "late_asleep"):
        print(n, *[show(out["reward"][n][nm]) for nm in ("edge", "swap", "erase")])
    dump(f"native_{k}", out)


def cpu(k):
    out = {}
    y = {}
    for a in ("old", "new"):
        path = D / f"forecast_{a}_{k}.npz"
        if not path.exists():
            continue
        data = np.load(path)
        assert np.array_equal(data["ids"], np.arange(144))
        names = data["names"].tolist()
        z = data["values"].astype(float)
        assert z.shape == (144, 8, 2520, 2) and np.isfinite(z[:, :4]).all()
        report = out[a] = {}
        y[a] = z
        gpu = native(k, a == "old")
        if gpu:
            w = gpu[0]
            assert w.shape[0] == len(z)
            for j in range(w.shape[1]):
                dif = np.array(z[:, j, :, 0] - w[:, j, :, 0])
                if j:
                    dif = z[:, 0, :, 0] - w[:, 0, :, 0] - dif
                report["control_" + names[j]] = dict(
                    mean=float(dif.mean()),
                    late=float(dif[late].mean()),
                    mean_absolute=float(np.abs(dif).mean()),
                    corr=float(np.corrcoef(z[:, j, :, 0].ravel(), w[:, j, :, 0].ravel())[0, 1]),
                    byworld=np.percentile(dif.mean(1), [5, 50, 95]),
                )
                print(a, k, names[j], "CPU minus GPU mean control", round(dif.mean() * 1000, 4))
        for e, o in enumerate(("reward", "end")):
            anchor = z[:, 0, :, e]
            report[o] = {
                tag: stats(
                    [-anchor, *[anchor - z[:, j, :, e] for j in range(1, 4)]],
                    ["loss", "other", "empty", "life"],
                    m,
                )
                for tag, m in groupset.items()
            }
        for law, ties in groups()[1].items():
            v = z[:, names.index(law + "_same"), :, 0] - z[:, names.index(law + "_other"), :, 0]
            assert np.array_equal(np.sort(ties.flatten()), np.where(np.isfinite(v).all(1))[0])
            report[law] = {tag: signed(v, law, m, ties) for tag, m in groupset.items()}
            key = "late_recovery" if law == "recover_period" else "late_hit"
            print(a, k, law, "late", show(report[law]["late"]["delta"]), key, show(report[law][key]["delta"]))
    if len(y) == 2:
        comp = {}
        for e, o in enumerate(("reward", "end")):
            u = y["new"][:, :4, :, e]
            v = y["old"][:, :4, :, e]
            edge = u[:, 0] - v[:, 0]
            comp[o] = {
                tag: stats(
                    [edge, *[edge - (u[:, j] - v[:, j]) for j in (1, 2, 3)]],
                    ["edge", "extra_swap", "extra_erase", "extra_life"],
                    m,
                )
                for tag, m in groupset.items()
            }
        out["difference"] = comp
    if out:
        dump(f"paired_{k}", out)


def empty():
    record = native(2, blank=True)
    if not record:
        return
    y, names, ii = record
    out = {}
    for scene, mask in groupset.items():
        g = mask[ii]
        out[scene] = dict(
            n=int(g.sum()),
            **dict(
                zip(
                    names[1:],
                    estimate([(y[:, 0, :, 0] - y[:, j, :, 0])[g] for j in range(1, len(names))], receiver[ii][g]),
                )
            ),
        )
    dump("blank", out)


if __name__ == "__main__":
    for checkpoint in [2, 1]:
        paired_native(checkpoint)
        cpu(checkpoint)
    empty()
