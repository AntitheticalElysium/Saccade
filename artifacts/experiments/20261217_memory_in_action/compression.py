"""Cross policy compression challenge: compare spatial content at fixed address, clock and query slots."""

from .core import OLD, torch, np, RUN, restore, save, measure, write, log, sys, time, D
from .dataset import dataset, branch
from .sweep import rebuild, SEEDS, predict
from importlib import import_module
from scipy.linalg import solve
from scipy.sparse import csr_matrix


def codebooks(cap=1536):
    # Appendix B normalized construction; basis 1 rotated to identity, each block shuffled with the 12-11 seed.
    art = import_module("artifacts.experiments.20261211_linear_capacity.certificate")
    width = 256
    G = art.vocab(16, cap)[:, :width].astype(float) / 16
    assert np.array_equal(G[:width], np.eye(width))
    g = np.random.default_rng(52801)
    B = [np.eye(width)]
    while len(B) * width < cap:
        r, d = np.linalg.qr(g.normal(size=(width - 1, width - 1)))
        q = np.eye(width)
        q[1:, 1:] = r * np.sign(np.diag(d))
        u = np.full(width, -1 / np.sqrt(width))
        u[0] += 1
        h = np.eye(width) - 2 * np.outer(u, u) / (u @ u)
        B.append(h @ q @ h.T)
    B = np.concatenate(B)
    p = np.random.default_rng(90213)
    for i in range(width, cap, width):
        ids = p.permutation(width)
        G[i : i + width] = G[ids + i]
        B[i : i + width] = B[ids + i]
    rng = torch.Generator().manual_seed(20261128)
    a = torch.randn(2048, 64, generator=rng) * (torch.rand(2048, 64, generator=rng) < 0.1)
    return dict(mub=G, balanced=B), a.T.contiguous()


def recover(h, count, v, reg=0.0001, check=False):
    n = len(v)
    D = h.shape[1]
    # argmin sum_i count_i ||h_i W - v_i||² + reg ||W||²
    if n <= D:
        k = h @ h.T
        if hasattr(k, "toarray"):
            k = k.toarray()
        regdiag = reg / count
        k.flat[:: n + 1] += regdiag
        result = v - regdiag[:, None] * solve(k, v, assume_a="pos", check_finite=False, overwrite_a=True)
    else:
        g = h.T * count
        system = g @ h
        system.flat[:: D + 1] += reg
        result = h @ solve(system, g @ v, assume_a="pos", check_finite=False, overwrite_a=True)
    if check:
        if hasattr(h, "toarray"):
            h = h.toarray()
        w = np.arange(n).repeat(count)
        a = h[w]
        G = a @ a.T
        G.flat[:: len(G) + 1] += reg
        direct = h @ (a.T @ solve(G, v[w], assume_a="pos", check_finite=False))
        np.testing.assert_allclose(result, direct, atol=2e-6, rtol=1e-6)
    return result


@torch.no_grad()
def collect(quick=False):
    m, cfg, split = OLD.make("cpu")
    geo = restore("camera")
    eps = split["dev"]
    idx = OLD.data("dev_panel")["rows"]
    cells = geo["cells"]
    offset = geo["offset"]
    d = dataset("dev")
    bases, whg = codebooks()
    for mode in ["mub", "balanced", "hash"]:
        a = whg[:16].numpy().astype(float) if mode == "hash" else bases[mode][:16]
        a = csr_matrix(a) if mode == "hash" else a
        recover(a, np.arange(16) % 4 + 1, bases["mub"][:16, :12], check=True)
    start = time.monotonic()
    games = np.unique(idx[:, 0])
    for left in range(0, len(games), 32):
        key = f"compressed{left:04d}"
        if not quick and (RUN / (key + ".npz")).exists():
            continue
        records = []
        for e in games[left : left + (2 if quick else 32)]:
            ids = np.where(idx[:, 0] == e)[0]
            T = int(idx[ids, 1].max() + 1)
            assert np.all(idx[ids, 1] >= 16)
            pos = D.position(cfg["memory"]["sensor"], eps[e], np.arange(T)).astype(int)
            frame = torch.from_numpy(D.frames_of(eps[e], 0, T - 1))
            obs = (
                torch.cat([m.perception.periphery(f[None])[0][0] for f in frame.split(32)])[:, cells]
                .half()
                .double()
                .numpy()
            )
            keys = pos[:, None] + offset
            # Stable first-seen order, so a change in later visits cannot reorder earlier codes.
            unique, t0, look = np.unique(keys.reshape(-1, 2), axis=0, return_index=True, return_inverse=True)
            order = t0.argsort()
            uq = unique[order]
            nx = len(uq)
            look = np.argsort(order)[look]
            assert nx <= len(bases["mub"])
            phi = torch.as_tensor(uq).float() @ torch.as_tensor(geo["freq"]).float().T
            h = torch.relu(torch.cat((phi.cos(), phi.sin()), 1) @ whg - 5.076507329940796)
            sparse = csr_matrix(h.numpy().astype(float))
            by_address = {tuple(a): j for j, a in enumerate(uq)}
            for row in ids:
                t = idx[row, 1]
                query = pos[t] + geo["delta"]
                support = d["count"][row].numpy() > 0
                sel = np.array([by_address.get(tuple(k), -1) for k in query])
                a = look[: (t - 4) * len(cells)]
                n = a.max() + 1
                assert np.array_equal((sel >= 0) & (sel < n), support)
                counts = np.bincount(a)
                sums = np.zeros((n, 16))
                np.add.at(sums, a, obs.reshape(-1, 16)[: len(a)])
                mean = sums / counts[:, None]
                np.testing.assert_array_equal(counts[sel[support]], d["count"][row, support].numpy())

                def gather(v):
                    output = np.zeros((len(query), 16), "f2")
                    output[support] = v[sel[support]]
                    return output

                control = gather(mean)
                diff = control.astype(float) - d["mean"][row].numpy()
                error = np.sqrt(np.mean(diff**2))
                assert error < 0.0025, error
                rec = dict(index=row, load=n, mean=control, err=error)
                for mode, H in {**bases, "hash": sparse}.items():
                    rec[mode] = gather(recover(H[:n], counts, mean))
                rec["empty"] = int((h[:n].sum(1) == 0).sum())
                records.append(rec)
        z = {k: np.stack([r[k] for r in records]) for k in records[0]}
        if not quick:
            save(key, **z)
        if quick or left % 128 == 0:
            log(left, round(time.monotonic() - start, 1), max(z["load"]), max(z["err"]))
        if quick:
            return


def packaged():
    parts = [dict(np.load(x)) for x in sorted(RUN.glob("compressed????.npz"))]
    z = {k: np.concatenate([x[k] for x in parts]) for k in parts[0]}
    assert len(z["index"]) == 6029
    rev = z["index"].argsort()
    np.testing.assert_array_equal(z["index"][rev], np.arange(6029))
    return {k: v[rev] for k, v in z.items()}


def info():
    q = packaged()
    x = dataset("dev")
    ok = x["count"].numpy() > 0
    e = x["ep"].numpy()
    high = q["load"] > 256
    report = dict(
        load=np.quantile(q["load"], [0, 0.5, 0.9, 0.99, 1]),
        high=int(high.sum()),
        max_rms=q["err"].max(),
        silent=q["empty"].sum() / q["load"].sum(),
    )
    for m in ("hash", "mub", "balanced"):
        diff = (q[m].astype(float) - q["mean"]) ** 2
        report[m] = {
            name: measure(e, diff.mean(-1), sel)
            for name, sel in (("all", ok), ("high", ok & high[:, None]), ("low", ok & ~high[:, None]))
        }
    write("compression", report)
    log(report)


def grade():
    from .grades import metrics

    compressed = packaged()
    x = dataset("dev")
    groups = {}
    for task in ["old", "5", "7"]:
        z = branch("dev", task)
        y = {k: v.numpy() for k, v in z.items()}
        ep = y["rows"][:, 0]
        mask = y["rows"][:, 2] == 0
        p = {}
        for seed in SEEDS:
            net = rebuild("mean", seed, "old", "cpu")
            for key in ("mean", "mub", "balanced", "hash"):
                est = predict(net, {**x, "mean": torch.tensor(compressed[key])}, z)[0].numpy()
                p.setdefault(key, []).append(est)
            log("evaluated", task, seed)
        m = {k: metrics(np.stack(v), y) for k, v in p.items()}
        save("compressed_" + task, **{k: np.stack(v) for k, v in p.items()})
        groups[task] = {
            k: {
                "all": measure(ep, v["value"].mean(0), mask, m["mean"]["value"].mean(0)),
                "loaded": measure(
                    ep,
                    v["value"].mean(0),
                    mask & (compressed["load"][y["index"]] > 256),
                    m["mean"]["value"].mean(0),
                ),
                "change": measure(
                    ep, (np.stack(p[k]).argmax(-1) != np.stack(p["mean"]).argmax(-1)).mean(0), mask
                ),
            }
            for k, v in m.items()
        }
    write("compression_value", groups)


if __name__ == "__main__":
    if "--grade" in sys.argv:
        grade()
    else:
        collect("--smoke" in sys.argv)
        if "--smoke" not in sys.argv:
            info()
