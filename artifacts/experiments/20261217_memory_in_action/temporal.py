"""Self-distilled score for choosing an earlier pose. Inputs are two features of a sensory encounter, no environmental targets."""

from .core import D, OLD, torch, np, restore, save, write, measure, log, sys, time, RUN, guard
from scipy.optimize import minimize


def groups(pos, offset):
    x = pos[:, None] + offset
    width = np.ptp(x[..., 1]) + 1
    code = (x[..., 0] * width + x[..., 1]).flatten()
    rank = code.argsort(kind="stable")
    column = code[rank]
    n = len(offset)
    change = np.r_[True, np.diff(column) != 0]
    first = np.maximum.accumulate(np.where(change, np.arange(len(code)), 0))
    rhs = np.where((~change) & (np.diff(rank // n, prepend=0) > 8))[0]
    length = rhs - first[rhs]
    # Full elapsed history of these sites, with no crop, occupancy or outcome filtering.
    rows = np.repeat(np.arange(len(rhs)), length)
    prior = first[rhs][rows] + np.arange(len(rows)) - np.repeat(length.cumsum() - length, length)
    cur = rank[rhs]
    return cur, rows, rank[prior], length


def inputs():
    z = restore("camera")
    ck = torch.load(OLD.W / "ckpt_10.pt", weights_only=False, map_location="cpu", mmap=True)
    psi = ck["model"]["denoiser.place.location.psi"].numpy()[z["cells"]].astype(float)
    residual = psi - z["offset"] @ z["freq"].T
    # Equal-address similarity from the phase residuals of the two sensors.
    return z, np.cos(residual[:, None] - residual).mean(2)


@torch.no_grad()
def collect():
    m, cfg, split = OLD.make("cpu")
    z, score = inputs()
    cells = z["cells"]
    C = len(cells)
    save("affinity", score=score)
    for role in ["valid", "train", "dev"]:
        eps = split["dev" if role == "dev" else "train"]
        ids = np.unique(OLD.data(role + "_panel")["rows"][:, 0])
        tic = time.monotonic()
        for lo in range(0, len(ids), 64):
            guard()
            name = f"time_{role}_{lo:04d}"
            if (RUN / (name + ".npz")).exists():
                continue
            group = []
            for e in ids[lo : lo + 64]:
                n = min(eps[e].T, 256)
                pos = D.position(cfg["memory"]["sensor"], eps[e], np.arange(n)).astype(int)
                cur, j, p, num = groups(pos, z["offset"])
                if not len(cur):
                    continue
                frame = torch.tensor(D.frames_of(eps[e], 0, n - 1))
                x = (
                    torch.cat([m.perception.periphery(t[None])[0][0] for t in frame.split(32)])[:, cells]
                    .flatten(0, 1)
                    .float()
                    .numpy()
                )
                assert np.all((cur[j] // C - p // C) > 8)
                assert np.all(pos[cur[j] // C] + z["offset"][cur[j] % C] == pos[p // C] + z["offset"][p % C])
                group.append(
                    dict(
                        count=num.astype("i2"),
                        ep=np.full(len(num), e, "i4"),
                        when=(cur // C).astype("i2"),
                        cell=cells[cur % C].astype("i2"),
                        diff=(x[p] - x[cur[j]]).astype("f2"),
                        lag=(cur[j] // C - p // C).astype("i2"),
                        sim=score[cur[j] % C, p % C].astype("f"),
                    )
                )
            save(name, **{k: np.concatenate([v[k] for v in group]) for k in group[0]})
            if lo % 256 == 0:
                log(role, lo, len(ids), round(time.monotonic() - tic, 1))


def load(role, size=None):
    parts = [dict(np.load(p)) for p in sorted(RUN.glob(f"time_{role}_????.npz"))]
    out = {k: np.concatenate([v[k] for v in parts]) for k in parts[0]}
    if size is not None and len(out["count"]) > size:
        subset = np.zeros(len(out["count"]), bool)
        subset[np.random.default_rng(170021).choice(len(subset), size, replace=False)] = True
        take = np.repeat(subset, out["count"])
        out = {k: v[take if k in ["sim", "diff", "lag"] else subset] for k, v in out.items()}
    return out


def features(a):
    x = np.column_stack([a["sim"].astype(float) - 1, np.log(a["lag"].astype(float))])
    offsets = a["count"].astype(int).cumsum() - a["count"]
    ix = np.repeat(np.arange(len(offsets)), a["count"])
    return x, offsets, ix


def fit(a, mode):
    x, o, j = features(a)
    d = a["diff"].astype("f")
    sd = x.std(0).clip(1e-12)
    x = x / sd * np.array([mode != "time", mode != "geometry"])

    # The derivative of an expected read is its covariance with the scoring features.
    def value(w):
        h = x @ w
        u = np.exp(h - np.maximum.reduceat(h, o)[j])
        weights = u / np.add.reduceat(u, o)[j]
        pred = np.add.reduceat(weights[:, None] * d, o, axis=0)
        dot = np.einsum("nd,nd->n", d, pred[j]) - np.sum(pred * pred, axis=1)[j]
        grad = (weights * dot) @ x * 2 / pred.size
        return np.mean(pred**2), grad

    base, grad = value(np.zeros(2))
    v = np.array([0.34, -0.47])
    for k in range(2):
        delta = np.eye(2)[k] * 1.0e-5
        estimated = (value(v + delta)[0] - value(v - delta)[0]) / (2.0e-5)
        np.testing.assert_allclose(estimated, value(v)[1][k], atol=1.0e-7, rtol=1.0e-4)
    result = minimize(value, np.zeros(2), jac=True, method="BFGS", options=dict(gtol=1.0e-7, maxiter=70))
    log(mode, base, result.fun, result.x, result.success)
    return dict(
        coef=result.x / sd,
        normalized=result.x,
        loss=float(result.fun),
        initial=base,
        gradient=grad,
        success=bool(result.success),
        steps=result.nit,
    )


def evaluate(a, models):
    x, o, j = features(a)
    end = o + a["count"] - 1
    y = a["diff"].astype("f")
    loss = np.mean(y * y, axis=1)
    ref = loss[end]
    ep = a["ep"]
    scores = {}
    use = a["count"] > 1
    for k, v in models.items():
        h = x @ np.asarray(v["coef"])
        top = np.maximum.reduceat(h, o)
        u = np.exp(h - top[j])
        pred = np.add.reduceat(y * u[:, None], o, axis=0) / np.add.reduceat(u, o)[:, None]
        select = np.minimum.reduceat(np.where(h == top[j], np.arange(len(j)), len(j)), o)
        scores[k] = dict(
            hard=measure(ep, loss[select], y=ref),
            smooth=measure(ep, np.mean(pred**2, axis=1), y=ref),
            latest=measure(ep, select == end, use),
            age=measure(ep, a["lag"][select]),
            first=measure(ep, select == o, use),
        )
    return scores


def assess():
    train = load("train", 40000)
    models = {name: fit(train, name) for name in ("geometry", "time", "joint")}
    write("kernel", dict(sites=len(train["ep"]), games=len(np.unique(train["ep"])), models=models))
    for part in ("valid", "dev"):
        test = load(part)
        summary = evaluate(test, models)
        write("registration_" + part, summary)
        log(
            part,
            [(k, q["latest"]["mean"], q["hard"]["mean"], q["smooth"]["mean"]) for k, q in summary.items()],
        )


if __name__ == "__main__":
    if "--fit" not in sys.argv:
        collect()
    assess()
