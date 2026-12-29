"""Can snapshots of the actual model say how two earlier measurements are related?
This is an analyst's linear read. There is no new information or learning inside the model."""

from base30 import C, B, torch, np, save, sha, HERE, RUN, GPU, check
import linear30 as L
import time, sys, json
import physical29 as J
from unittest.mock import patch

EARLY = np.arange(256, 705, 64)
W = 8
DELAY = [0, 64, 256]
A, BT = EARLY - 256, EARLY - 64
ORD = ("signed", "using_signed", "scalar", "distance")
DIMS = [(0, 2), (2, 3), (3, 4)]


def targets():
    paths = np.concatenate(
        [
            np.stack(
                [C.load(g, m, 28439)["pose"].numpy().astype(float) for m in L.MEASURE],
                1,
            )
            for g in L.ORDER
        ]
    )
    assert paths.shape[:2] == (360, 3)
    obj = []
    for delta in DELAY:
        tick = EARLY + delta - 1
        observed = J.turn(
            -paths[:, :, tick, 2], paths[:, :, A, :2] - paths[:, :, BT, :2]
        )
        exact = J.turn(
            -paths[:, 0:1, tick, 2], paths[:, 0:1, A, :2] - paths[:, 0:1, BT, :2]
        )
        exact = np.broadcast_to(exact, observed.shape)
        distance = J.norm(exact)
        y = np.concatenate(
            [
                exact - observed,
                (distance - J.norm(observed))[..., None],
                distance[..., None],
            ],
            -1,
        )
        assert np.max(abs(y[:, 0, :, :3])) == 0
        obj.append((observed, y))
    assert np.max(abs(obj[0][1][..., 2:] - obj[2][1][..., 2:])) < 1.0e-9
    return obj


def exact_read(x, delta):
    # The active snapshot has already been rotated into the current temporal and physical frame.
    l = B.clock(torch.tensor([-255 - delta, -63 - delta])).numpy()
    return x.reshape(*x.shape[:3], 2, 24) @ (l[0] - l[1])


def regress(x, y, dev):
    # For a low-dimensional source, compute the same model by primal ridge.
    # This avoids unstable differences of large sums for the low-rank active positive control.
    tr, va = 240 * 3 * W, 264 * 3 * W
    z = torch.as_tensor(y.reshape(-1, 4), dtype=torch.double, device=dev)
    m = z[:tr].mean(0)
    sd = z[:tr].std(0, unbiased=False).clamp_min(1e-6)
    truth = (z - m) / sd
    if x.shape[-1] < 1024:
        v = torch.as_tensor(x.reshape(-1, x.shape[-1]), dtype=torch.double, device=dev)
        v = (v - v[:tr].mean(0)) / v[:tr].std(0, unbiased=False).clamp_min(1e-6)
        v /= v[:tr].square().sum(1).mean().sqrt()
        base = v[:tr].T @ v[:tr]
        rhs = v[:tr].T @ truth[:tr]
        features = v[tr:]
    else:
        with patch.object(L, "N", W):
            k = L.kernel(x, dev=dev)
        base = (k[:tr].double() + k[:tr].T.double()) * 0.5
        features = k[tr:].double()
        del k
        rhs = truth[:tr]
    trials = []
    metric = []
    for lam in L.PENALTY:
        check()
        mat = base.clone()
        mat.diagonal().add_(float(lam))
        w = torch.linalg.solve(mat, rhs)
        p = features @ w
        assert torch.isfinite(p).all()
        err = (p[: va - tr] - truth[tr:va]).square().mean(0)
        metric.append([float(err[a:b].mean()) for a, b in DIMS])
        trials.append((p[va - tr :] * sd + m).cpu().numpy())
        del mat
    score = np.asarray(metric)
    chosen = score.argmin(0)
    pred = np.concatenate([trials[i][:, a:b] for (a, b), i in zip(DIMS, chosen)], -1)
    return pred.reshape(96, 3, W, 4), dict(loss=score, penalty=L.PENALTY[chosen])


def errors(pair, pred):
    body, y = (v[264:] for v in pair)
    return np.stack(
        [
            J.norm(y[..., :2] - pred[..., :2]),
            abs(J.norm(body + pred[..., :2]) - y[..., 3]),
            abs(y[..., 2] - pred[..., 2]),
            abs(y[..., 3] - pred[..., 3]),
        ],
        -1,
    ).mean(2)


def baseline(pair):
    y = pair[1]
    c = np.zeros_like(y[264:])
    c[..., 3] = np.mean(y[:240, ..., 3])
    return errors(pair, c)


def score(s):
    out = {}
    for name in s:
        for i, mode in enumerate(L.MEASURE):
            for k, (d, reading) in enumerate(zip(DELAY, s[name])):
                own = reading[:, i]
                where = out.setdefault(name, {}).setdefault(mode, {})[d] = dict(
                    absolute=own.mean(0)
                )
                for what, v in [
                    ("raw", s["reported"][k]),
                    ("initial", s[name][0]),
                    ("reset", s["current"][k]),
                ]:
                    where[what] = [L.interval(a) for a in (own - v[:, i]).T]
                if name + "_exchanged" in s:
                    where["swap"] = [
                        L.interval(a) for a in (own - s[name + "_exchanged"][k][:, i]).T
                    ]
    return out


def test():
    vals = targets()
    g = np.random.default_rng(94)
    obs = vals[0][0]
    x = g.standard_normal((360, 3, W, 9)).astype("float32")
    dates = g.standard_normal((9, 4))
    y = x @ dates
    p, _ = regress(x, y, "cpu")
    assert abs(p - y[264:]).max() < 0.001
    H = g.standard_normal((360, 3, 8, 2, 24))
    for n, d in enumerate(DELAY):
        t = EARLY + d - 1
        data = torch.as_tensor(H, dtype=torch.float32)
        import evidence29 as I

        act = I.center(data, torch.zeros(data.shape[:3]), torch.as_tensor(t))
        a = exact_read(act.numpy(), d)
        change = B.clock(torch.tensor(A)) - B.clock(torch.tensor(BT))
        b = (data @ change[None, None, :, :, None]).squeeze(-1).numpy()
        assert np.max(abs(a - b)) < 0.0001
    proof = dict(
        code=sha(__file__),
        solver=np.max(abs(p - y[264:])),
        fixed=np.max(abs(a - b)),
        examples=obs.shape,
    )
    print(proof)
    save("twodates_check", proof)


def run(name):
    assert GPU and json.loads((HERE / "twodates_check.json").read_text())[
        "code"
    ] == sha(__file__)
    torch.backends.cuda.matmul.allow_tf32 = False
    samples = targets()
    table = {"reported": [baseline(pair) for pair in samples]}
    tests = {}
    fits = {}
    tic = time.monotonic()
    for who in ["h", "current", "carry"] + (["active"] if name == "joint" else []):
        x, _, _, _, model = L.open_data(name, who)
        tests[who] = []
        for pair, d in zip(samples, DELAY):
            cut = d // 64
            z = x[:, :, cut : cut + W]
            p, r = regress(z, pair[1], "cuda")
            tests[who].append(r)
            fits[who + str(d)] = p
            table.setdefault(who, []).append(errors(pair, p))
            table.setdefault(who + "_exchanged", []).append(
                errors(pair, p[np.arange(96) ^ 2])
            )
            if who == "active":
                true = p.copy()
                true[..., :2] = exact_read(z[264:], d)
                # Last two metrics have no native equivalent, so omit them in the report.
                table.setdefault("native", []).append(errors(pair, true))
        print(
            who,
            round(time.monotonic() - tic, 2),
            [np.round(e.mean(0)[1:, 0], 4) for e in table[who]],
            flush=True,
        )
        del x, z
    summary = score(table)
    for bydelay in summary.get("native", {}).values():
        for entry in bydelay.values():
            for key in list(entry):
                entry[key] = entry[key][:2]
    path = RUN / f"twodates_{name}.npz"
    np.savez_compressed(path, **fits)
    save(
        f"twodates_{name}",
        dict(
            source=sha(__file__),
            ridge=sha(L.__file__),
            model=model,
            data=sha(path),
            measures=ORD,
            score=summary,
            selection=tests,
        ),
    )


if __name__ == "__main__":
    if sys.argv[1] == "test":
        test()
    else:
        for n in sys.argv[1:]:
            run(n)
