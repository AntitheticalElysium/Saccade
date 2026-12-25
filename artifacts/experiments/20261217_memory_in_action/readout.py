"""Single-history diagnostic. Train only on unedited TRAIN experiences. Never feed labels to policies."""

from .core import restore, np, measure, write, save, log, RUN, P
from .dataset import arr
from importlib import import_module


def target(role):
    epi, labels, s, off = import_module(P + ".panels").labels(role == "dev")
    e = arr(role, "actor", "ep")
    t = arr(role, "actor", "t")
    y = labels["s_ach"][s[e] + t].astype(float)
    assert not y[t == 0].any()
    return arr(role, "actor", "b").astype(float), y


def linear():
    from scipy.special import expit
    from scipy.optimize import minimize

    x, y = target("train")
    loc = x.mean(0)
    sd = x.std(0).clip(1e-4)

    def phi(x):
        return np.c_[(x - loc) / sd, np.ones(len(x))]

    x = phi(x)
    # Reparameterize the same linear objective to de-correlate activations.
    H = x.T @ x + np.eye(x.shape[1]) * 4
    U = np.linalg.inv(np.linalg.cholesky(H).T) * np.sqrt(len(y))

    def run(v):
        w = U @ v.reshape(x.shape[1], -1)
        pred = x @ w
        cost = (np.logaddexp(0, pred) - y * pred).sum() + 0.5 * (w[:-1] ** 2).sum()
        grad = x.T @ (expit(pred) - y)
        grad[:-1] += w[:-1]
        return cost / len(y), (U.T @ grad).ravel() / len(y)

    # Start with the same unbiased priors for every class. Fixed penalty, no calibration on edits.
    v = minimize(
        run,
        np.zeros(x.shape[1] * 22),
        jac=True,
        method="L-BFGS-B",
        options=dict(maxiter=1200, ftol=1.0e-9, gtol=1.0e-6),
    )
    log(v.success, v.message, v.nit)
    w = U @ v.x.reshape(x.shape[1], 22)
    xdev, ydev = target("dev")
    base = expit(phi(xdev) @ w)
    z = restore("rewards")
    b = z["state"]
    x = phi(b.reshape(-1, b.shape[-1]))
    score = expit(x @ w).reshape(len(b), 3, 22)
    save("one_read", actual=ydev, dev=base, belief=score, epochs=v.nit, converged=v.success)


def audit():
    z = restore("rewards")
    scores = restore("one_read")
    p = scores["belief"]
    e, t, u, v, j, k, i = z["table"].T
    idx = np.arange(len(e))
    at = p[idx, :, j]
    ot = p[idx, :, k]
    marks = restore("events")
    dev = scores["dev"]
    y = scores["actual"]
    hold = arr("dev", "actor", "ep")
    rel = at[:, 2] - at[:, 1]
    reverse = ot[:, 1] - ot[:, 2]
    # One read under one history, asked to tell the two candidates apart with no original-state baseline.
    a = (at[:, 1] < ot[:, 1]).astype(float)
    c = (ot[:, 2] < at[:, 2]).astype(float)
    comp = 0.5 * (a + c)
    baseline = 0.5 * ((at[:, 0] < ot[:, 0]).astype(float) + (at[:, 0] >= ot[:, 0]).astype(float))
    masks = dict(
        real=i < 0,
        choices=i >= 0,
        balanced=marks["matched"],
        close=marks["near"],
        older=np.minimum(t - u, t - v) > 96,
    )
    for item in np.unique(j):
        masks["real_" + str(item)] = (j == item) & (i < 0)
        masks["plans_" + str(item)] = (j == item) & (i >= 0)
    out = {}
    for name, m in masks.items():
        if not m.any():
            continue
        out[name] = dict(
            intact=measure(e, at[:, 0], m),
            relative=measure(e, at[:, 2], m, at[:, 1]),
            symmetric=measure(e, 0.5 * (rel + reverse), m),
            single=measure(e, comp, m, baseline),
            within=measure(e, (rel > 0).astype(float), m),
        )
    items = {}
    for item in np.unique(j):
        s = y[:, item] == 1
        items[str(item)] = dict(
            sensitivity=measure(hold, dev[:, item] > 0.5, s),
            precision=measure(hold, s, dev[:, item] > 0.5),
            on=measure(hold, dev[:, item], s),
            off=measure(hold, dev[:, item], ~s),
        )
    write(
        "single",
        dict(decoder=items, editing=out, fit=bool(scores["converged"]), epochs=int(scores["epochs"])),
    )
    log(out["choices"], out["balanced"])


if __name__ == "__main__":
    if not (RUN / "one_read.npz").exists() or not bool(restore("one_read")["converged"]):
        linear()
    audit()
