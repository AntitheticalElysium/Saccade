"""All trajectories through stop, one per game, fresh engine agreement and downstream cue integrity."""

from .common import C, OUT, np, torch, dump, log, measure, save
from .evaluate import cls
import sys


def survive(x):
    return (x.cumsum(-1) - x.astype(int)) == 0


def same(x, y):
    return (x == y).all(-1)


def summary(partial=False, extra=False, replica=False):
    stub = "rep" if replica else "change" if extra else "dream"
    suffix = "rep_" if replica else "mixed_" if extra else ""
    indices = np.asarray([int(p.stem[-3:]) for p in sorted(OUT.glob(stub + "???.npz"))])
    if not partial:
        np.testing.assert_array_equal(indices, np.arange(192))
    z = C.combine([dict(np.load(OUT / f"{stub}{n:03d}.npz")) for n in indices])
    g = np.load(C.OLD / "stochastic.npz")
    g = {k: v[indices] for k, v in g.items()}
    arms = C.read(OUT.parent / (suffix + "selection.json"))["arms"]
    ep = z["ep"]
    N = len(ep)
    assert len(np.unique(ep)) == len(ep)
    assert np.array_equal(z["truth"], g["step"][:N, 0])
    assert np.array_equal(z["action"], g["actions"][:N])
    assert np.array_equal(z["reward"], g["reward"][:N, 0])
    code = z["code"][0]
    target = z["truth"]
    a = z["action"]
    chosen = (a > 0) & (a <= 4)
    hit = cls(target, code)
    ref = g["step"][:N, 1:]
    live = survive(g["end"][:N, 1:])
    support = survive(~same(ref, target[:, None])) & live
    cnt = support.sum(1)
    freq = ((cls(ref, code)[..., None] == np.arange(len(code))) & support[..., None]).sum(1) / cnt.clip(1)[
        ..., None
    ]
    engine = (g["reward"][:N, 1:] * live * (0.997 ** np.arange(15))).sum(-1).mean(1)
    real_else = (~same(target[:, None], ref) & live).any(-1).mean(1)
    result = {}
    v = {}
    detail = {}
    data = C.Data()
    ix = data.starts[ep, None] + z["origin"][:, None] + np.arange(1, 16)
    np.testing.assert_array_equal(ep, [data.idx[u] for u in g["episode"]])
    actual = data.l["s_view"][ix].reshape(N, 15, 63)
    decoder = C.S.load_reader(C.W / "s1/results.reader.pt", C.W / "ckpt_10.pt", "cpu")

    for arm in arms:
        k = arm + "_"
        path = z[k + "step"]
        alive = survive(z[k + "death"])
        pos = path.cumsum(1)
        p = torch.as_tensor(np.concatenate([z["before"][:, None], z[k + "p"]], 1)).float()
        vlight = torch.as_tensor(np.concatenate([z["light"][:, None], z[k + "v"]], 1)).float()
        kind = []
        for u, w in zip(p.flatten(0, 1).split(128), vlight.flatten(0, 1).split(128)):
            kind.append(decoder(torch.cat([u[:, :63], w[:, None].expand(-1, 63, -1)], 2))["terr"].softmax(-1))
        terrain = torch.cat(kind).view(N, 16, 63, -1)
        truth = terrain[:, 1:].argmax(-1).numpy()
        vote = []
        for inp in [p, terrain]:
            score = C.Q.shift_scores(inp[:, :-1], inp[:, 1:])
            vote.append(C.Q.DELTA[score.argmin(-1)])
        camera = same(vote[0], path) & same(vote[1], path)
        recorded = same(path, target)
        drift = (~recorded & alive).any(1)
        first = (~recorded) & survive(~recorded) & alive
        possible = (same(ref, path[:, None]) & support).any(1)
        total = (z[k + "mean"] * alive * (0.997 ** np.arange(15))).sum(1)
        pred = {j: np.exp(z[k + "logs"][:, :, i].astype(float)) for i, j in enumerate(arms)}
        cond = chosen & survive(~recorded) & alive & (cnt >= 32)
        q = {}
        for method, u in pred.items():
            q[method] = dict(
                empirical_nll=measure(ep, -(np.log(u.clip(1e-12)) * freq).sum(2), cond),
                shift_brier=measure(ep, ((u - freq) ** 2).sum(2), cond),
                match_actual=measure(ep, np.take_along_axis(u, hit[..., None], 2)[..., 0], cond),
            )
        detail[arm] = dict(
            live=int(first.sum()),
            camera_agrees=int((first & camera).sum()),
            unsupported=int((first & ~possible).sum()),
            same_context=q,
        )
        v[arm] = dict(
            first=recorded[:, 0],
            all_alive=~drift,
            pose4=same(pos[:, 3], target[:, :4].sum(1)),
            pose8=same(pos[:, 7], target[:, :8].sum(1)),
            pose=same(pos[:, -1], target.sum(1)),
            match=recorded,
            camera=camera,
            ground=(truth == actual).mean(2),
            return_error=abs(total - engine),
            bias=total - engine,
            death_error=z[k + "death"].any(1).astype(float) - g["end"][:, 1:].any(-1).mean(-1),
            vs_sim=(~same(path[:, None], ref) & live & alive[:, None]).any(-1).mean(1),
            miss_unsupported=(first & ~possible).any(1),
            death=z[k + "death"].any(1),
            nll=-(np.log(pred[arm].clip(1e-12)) * freq).sum(2),
        )
    result["detail"] = detail
    result["real_else"] = measure(ep, real_else)
    for refarm in ["historical", arms[1]]:
        comparisons = {}
        for name, u in v.items():
            vals = {}
            for k, x in u.items():
                if k == "nll":
                    continue
                vals[k] = measure(ep, x, chosen if k == "match" else None, v[refarm][k])
            common = (
                survive(~same(z[refarm + "_step"], target))
                & chosen
                & (cnt >= 32)
                & survive(z[refarm + "_death"])
            )
            base = z[refarm + "_logs"].astype(float)

            def loss(k):
                return -(base[:, :, arms.index(k)].clip(-28) * freq).sum(-1)

            vals["nll_fixed_context"] = measure(ep, loss(name), common, loss(refarm))

            def proper(k):
                return ((np.exp(base[:, :, arms.index(k)]) - freq) ** 2).sum(2)

            vals["brier_fixed_context"] = measure(ep, proper(name), common, proper(refarm))
            comparisons[name] = vals
        result[refarm] = comparisons
    for name, row in result["historical"].items():
        log(
            N,
            name,
            [
                (k, round(r["mean"], 4))
                for k, r in row.items()
                if k
                in (
                    "pose",
                    "all_alive",
                    "ground",
                    "nll_fixed_context",
                    "brier_fixed_context",
                    "camera",
                    "return_error",
                )
            ],
        )
    if not partial:
        dump(suffix + "dreams", result)
        save(
            suffix + "paths",
            **{k: x for k, x in z.items() if not k.endswith(("_p", "_v"))},
            **{
                m + "_" + k: y
                for m, b in v.items()
                for k, y in b.items()
                if k in ("ground", "camera", "return_error")
            },
        )


if __name__ == "__main__":
    summary("--partial" in sys.argv, "--extra" in sys.argv, "--replica" in sys.argv)
