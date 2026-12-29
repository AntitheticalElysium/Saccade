"""Fit relative uncertainty only, on earlier TRAIN 20 walk segments. True field is held fixed.
No new prediction, policy, photograph, correspondence or simulator ID is an input to the fit.
"""

from pathlib import Path
import numpy as np, json, sys
from scipy.optimize import minimize, check_grad
import physical29 as J
from score29 import HERE, RUN, write, digest

MODES = ["clean", "good", "poor"]
TYPES = ["raw", "temp", "exponent", "pool", "length_power", "length_only"]
MU = np.log(0.001)
N0 = np.log(100.0)


def make(name):
    z = []
    src = json.loads((HERE / f"risk_source_{name}.json").read_text())
    base = RUN / f"risk-{name}"
    observed = np.arange(5, 1001)
    before = np.random.default_rng(5391).uniform(size=(24, len(observed), 16))
    s = np.floor(before * (observed[:, None] - 4)).astype(int)
    t = observed[None, :, None]
    w = np.arange(24)[:, None, None]
    assert (t - s >= 5).all()
    for mode in MODES:
        rows = []
        for j in range(0, 24, 2):
            with np.load(base / f"{mode}-{j}.npz") as f:
                assert src == json.loads(str(f["signature"]))
                assert int(f["group"]) == 20 and int(f["j"]) == j and str(f["mode"]) == mode
                rows.append([f[k].astype(np.float64) for k in ["risk", "h", "pose", "teacher"]])
        r, h, reported, ref = [np.concatenate(x) for x in zip(*rows)]
        measured = reported[w, s, :2] - reported[w, t, :2]
        true = J.turn(reported[w, t, 2] - ref[w, t, 2], ref[w, s, :2] - ref[w, t, :2])
        d = np.einsum("ntcd,ntkd->ntkc", h[:, observed], J.dates[s] - J.dates[t])
        err = np.sum((measured + d - true) ** 2, axis=-1)
        assert np.isfinite(err).all() and (r > 0).all()
        z.append((r, err))
    risk, err = [np.stack(x) for x in zip(*z)]
    path = np.broadcast_to(s, (3, *s.shape))
    end = np.broadcast_to(t - 1, path.shape)
    base = np.arange(3 * 24).reshape(3, 24, 1, 1) * 1001
    return dict(risk=np.log(risk), e=err, l=path + base, r=end + base)


class Intervals:
    def __init__(self, features, slots, skip=1):
        self.x = features["risk"]
        self.from_, self.until, self.e = [features[k][:, slots].reshape(-1)[::skip] for k in ("l", "r", "e")]
        self.n = self.until - self.from_
        self.logn = np.log(self.n)
        assert self.n.min() >= 4

    def pool(self, p):
        if hasattr(self, "prev") and self.prev[0] == p:
            return self.prev[1:]

        def average(x):
            y = np.cumsum(x, axis=-1).reshape(-1)
            return (y[self.until] - y[self.from_]) / self.n

        if abs(p) < 1.0e-5:
            m = average(self.x)
            slope = 0.5 * (average(self.x**2) - m * m)
            y = m + p * slope
        else:
            a = np.exp(p * (self.x - MU))
            z = average(a)
            assert np.all(z > 0)
            y = np.log(z) / p + MU
            slope = (average(a * self.x) / z - y) / p
        self.prev = (p, y, slope)
        return y, slope

    def full(self, arg, mode):
        a, b, p, c = params(arg, mode)
        x, dx = self.pool(p)
        v0 = MU + self.logn + a + b * (x - MU) + c * (self.logn - N0)
        v = np.exp(v0) + 0.0001
        obj = np.log(v) + 3 * np.log1p(self.e / (4 * v))
        gv = (1.0 - 3 * self.e / (4 * v + self.e)) * (1.0 - 0.0001 / v)
        return obj, v, gv, x, dx

    def objective(self, arg, mode):
        obj, v, gv, x, dx = self.full(arg, mode)
        a, b, p, c = params(arg, mode)
        deriv = np.array(
            [np.mean(gv), np.mean(gv * (x - MU)), b * np.mean(gv * dx), np.mean(gv * (self.logn - N0))]
        )
        return np.mean(obj), deriv[[0, 3] if mode == "length_only" else list(range(len(arg)))]

    def summary(self, arg, mode):
        obj, var, *_ = self.full(arg, mode)

        def summarize(x):
            return dict(zip(MODES, x.reshape(3, -1).mean(1)))

        return dict(
            mean=float(obj.mean()),
            per=summarize(obj),
            cover=summarize(self.e < 4 * var * (np.sqrt(20) - 1)),
            scale=summarize(np.sqrt(var)),
            error=summarize(np.sqrt(self.e)),
        )


def params(arg, mode):
    if mode == "length_only":
        return arg[0], 0.0, 1.0, arg[1]
    values = np.array([0.0, 1.0, 1.0, 0.0])
    values[: len(arg)] = arg
    return tuple(values)


def fit(name):
    data = make(name)
    print(data["risk"].shape, data["e"].shape)
    train = Intervals(data, slice(0, 16))
    check = Intervals(data, slice(16, 24))
    shots = Intervals(data, slice(0, 2), 257)
    grad = check_grad(
        lambda x: shots.objective(x, "length_power")[0],
        lambda x: shots.objective(x, "length_power")[1],
        np.array([0.1, 1.3, 0.35, -0.2]),
        epsilon=1.0e-6,
    )
    assert grad < 1.0e-4, grad
    report = dict(model=name, grad=grad, calibration={}, source=digest(__file__))
    knobs = report["calibration"]
    for label, fit in zip(
        TYPES, [[], [0.0], [0.0, 1.0], [0.0, 1.0, 0.65], [0.0, 1.0, 0.65, 0.0], [0.0, 0.0]]
    ):
        if fit:
            res = minimize(
                train.objective,
                np.array(fit),
                args=(label,),
                jac=True,
                method="L-BFGS-B",
                bounds=[(-12, 12), (-6, 6), (0.0, 1.0), (-3.0, 3.0)][: len(fit)],
                options=dict(ftol=1.0e-12, gtol=1.0e-7),
            )
            assert res.success, res
            a = res.x
        else:
            a = []
        grip = params(a, label)
        knobs[label] = dict(
            arguments=list(grip), train=train.summary(a, label), valid=check.summary(a, label)
        )
        print(label, np.round(grip, 4), knobs[label]["valid"], flush=True)
    valid = lambda tag: knobs[tag]["valid"]
    best = min(valid(k)["mean"] for k in TYPES)
    simple = sorted(TYPES, key=lambda t: [0, 1, 2, 3, 4, 2][TYPES.index(t)])
    choice = next(k for k in simple if valid(k)["mean"] <= best + 0.01)
    eligible = valid(choice)["mean"] < valid("raw")["mean"] and all(
        valid(choice)["per"][cond] < valid("raw")["per"][cond] + 0.10 for cond in MODES
    )
    report.update(choice=choice, acceptable=eligible)
    print("choice", choice, "acceptable", eligible, flush=True)
    write("risk_fit_" + name, report)


if __name__ == "__main__":
    fit(sys.argv[1])
