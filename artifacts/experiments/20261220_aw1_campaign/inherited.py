"""Decision 3.8 supplementary judge. Hold archived trajectories, actual fixation and context corruption fixed."""

from analysis import gather, judge, np, ROOT, save
from net import labels, DEV, setup, torch
from saccade import data as D, train as T
import evaluate as E
import agent, sys


def alignment():
    summary = {}
    source = D.load_split(T.load_cfg())
    for split in ("train", "dev"):
        eps = source[split] + (source["monitor"] if split == "train" else [])
        if split not in ["train", "dev"]:
            continue
        off, exo, acts = labels(split, eps)
        covered = np.zeros(len(acts), dtype=bool)
        for e, l in zip(eps, off):
            a = D.episode_fields(e)["actions_taken"].numpy()
            assert np.array_equal(a[: e.T], acts[l : l + e.T]) and not covered[l : l + e.T].any()
            covered[l : l + e.T] = True
        assert covered.all()
        summary[split] = dict(
            episodes=len(eps),
            monitor_included=len(source["monitor"]) if split == "train" else 0,
            transitions=len(acts),
            injected=int(exo.sum()),
        )
    print(summary)
    save("annotation", summary)


def historic():
    root = ROOT.parent / "20261216_aw1_readouts/run"
    records = []
    eta = []
    for j in range(0, 96, 2):
        with np.load(root / f"dev{j:03d}.npz") as z:
            records.append({k: z[k] for k in ["e", "expert", "fix", "target"]})
        g = torch.Generator().manual_seed(91402 + j)
        eta.append([torch.randn(2, 128, *shape, generator=g) for shape in [(81, 16), (9, 64), (8,)]])
    z = {k: np.concatenate([q[k] for q in records]) for k in records[0]}
    p, g, v = [torch.cat(x).to(DEV) for x in zip(*eta)]
    u = torch.tensor((z["fix"][:, :, 0] - 1) * 7 + z["fix"][:, :, 1] - 1, device=DEV)
    assert int(u.min()) >= 0 and int(u.max()) <= 48
    agent.choose = lambda prob, s: s.long()
    E.order = lambda eps: z["e"]
    E.condition = lambda a, args, follow, truth, *tail: dict(twin=truth)

    def forced(seed, n, d):
        lo, t = divmod(seed - 613911, 1003)
        ix = (slice(lo, lo + n), min(t, 127))
        return p[ix], v[ix], g[ix], u[ix], p[ix][:, 0, 0, None].expand(n, 17)

    E.actions = forced
    m, b, eye, stamp = E.load("motors", DEV)
    eps, info = E.worlds(m)
    E.histories("frozen96", m, b, eye, eps, info, stamp, limit=96, horizon=128)
    q = gather("samples_frozen96", 96)
    for x, y in [
        (q["rows"], z["e"]),
        (q["label"][:, :, 0], z["target"]),
        (q["mask"][:, :, 0], z["expert"]),
        (q["conf"][:, :, 3], u.cpu().numpy()),
    ]:
        np.testing.assert_array_equal(x, y)

    grade(q, root)


def grade(q, root):
    def compute(lp, acc):
        out = {}
        use = q["mask"]
        for j in range(8):
            out[f"h{j + 1}"] = np.c_[(lp[:, :, j] * use[:, :, j]).sum(1), use[:, :, j].sum(1)]
        first = use[:, :, 0]
        for name, mask in [("all", first)] + [
            (str(k), first & (q["label"][:, :, 0] == k)) for k in range(17)
        ]:
            out["log_" + name] = np.c_[(lp[:, :, 0] * mask).sum(1), mask.sum(1)]
            out["acc_" + name] = np.c_[(acc * mask).sum(1), mask.sum(1)]
        return out

    tab = {
        k: compute(-q["nll"][:, :, j, :].astype(float), q["top"][:, :, j] == q["label"][:, :, 0])
        for j, k in enumerate(q["names"].tolist())
    }
    for k in ("world", "raw"):
        vals = []
        for number in (16201, 16202, 16203):
            with np.load(root / f"motor_{k}_{number}.npz") as f:
                vals.append(f["pred"].astype(float).reshape(96, 128, 8, 17))
        each = torch.from_numpy(np.stack(vals)).double().softmax(-1).numpy()
        np.testing.assert_allclose(each.sum(-1), 1.0, rtol=0.0, atol=1.0e-12)
        lp = np.log(np.take_along_axis(each, q["label"][None, ..., None], -1)[..., 0].clip(min=1e-25))
        tab[k] = compute(lp.mean(0), (each[:, :, :, 0].argmax(3) == q["label"][None, :, :, 0]).mean(0))
    judge(
        tab,
        [("revise", "post"), ("revise", "raw"), ("revise", "world"), ("post", "world")],
        "readouts96",
        q["rows"],
    )


if __name__ == "__main__":
    if sys.argv[1] == "labels":
        alignment()
    elif sys.argv[1] == "grade":
        grade(gather("samples_frozen96", 96), ROOT.parent / "20261216_aw1_readouts/run")
    else:
        setup()
        historic()
