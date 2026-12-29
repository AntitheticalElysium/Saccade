"""Read competing derivatives without making any update, through Saccade's actual trainer."""

import math, sys, time, gc
from base30 import C, T, HERE, OLD, RUN, sha, TR, save, torch, np, GPU, check
import develop30 as A

BLOCKS = (1, 7, 14)
MODES = ("clean", "good", "poor")


def group(arm, model, head, terms, total):
    var = {
        "fourth": model.belief.mixers[3].core.in_proj.weight,
        "sixth": model.belief.mixers[5].core.in_proj.weight,
        "listener": head.listen.weight,
        "location": head.express.weight
        if arm.mode == "direct"
        else head.change[-1].weight,
        "scale": head.mass[-1].weight,
    }

    def deriv(loss):
        values = torch.autograd.grad(
            loss, tuple(var.values()), retain_graph=True, allow_unused=True
        )
        return {
            k: (torch.zeros_like(var[k]) if x is None else x).flatten().float()
            for k, x in zip(var, values)
        }

    assert not model.harmoniser.training
    screen = model.harmoniser(TR.groups(terms))
    if arm.start == "world":
        screen = screen + terms["noise"] + terms["movement"] + terms["distance"]
    space = arm.scale * terms["space"]
    got = deriv(total)
    learn = deriv(space)
    other = deriv(screen)
    again = deriv(total)
    only = arm.interface in ("lesson", "together")
    out = {}
    for k in var:
        a, b = learn[k], other[k]
        base = got[k]
        ref = a if only else a + b
        scale = (a.norm() + (0 if only else b.norm())).clamp_min(1.0e-9)
        out[k] = torch.stack(
            (
                a.norm(),
                b.norm(),
                base.norm(),
                a @ b,
                (base - ref).norm() / scale,
                (base - again[k]).norm() / scale,
            )
        )
    result = torch.stack(list(out.values())).cpu().numpy().astype(float)
    assert np.isfinite(result).all()
    assert result[:, 4].max() < 0.05 and result[:, 5].max() < 0.001, result
    return dict(zip(out, result))


def load(config, name, proof):
    doc, arm, spec = A.settings(config + ".json", name)
    engine = A.Engine(arm)
    if proof:
        torch.manual_seed(29)
        with torch.no_grad():
            engine.head.listen.weight.normal_(std=0.025)
            engine.head.express.weight.normal_(std=0.01)
        saved = 0
        stamp = "test"
    else:
        path = RUN / (doc["label"] + "-" + name) / "latest.pt"
        stamp = sha(path)
        saved, logs = A.restore(path, A.verify_spec(arm, spec), engine)
        assert saved == spec["groups"]
    engine.net.harmoniser.eval()
    return arm, engine, saved, stamp


def one(config, key, proof=False):
    arm, e, g, stamp = load(config, key, proof)
    start = A.identity(e)
    stats = []
    tic = time.monotonic()
    for j in range(0, 2 if proof else 24, 2):
        mode = MODES[(j // 2 + 2) % 3]
        n = 64 if proof else 960
        data = C.block([(20, j + r, mode, 28439) for r in (0, 1)], total=n)
        context = C.zeros(2, n, e.net, C.DEV)

        def get(bridge, terms, total):
            row = group(arm, e.net, e.head, terms, total)
            stats.append(dict(walk=j, mode=mode, step=i, data=row))

        for i in range(n // 64):
            check()
            update = g * 15
            grab = i in BLOCKS if not proof else True
            # The ordinary bootstrap predicate uses the current age.
            rng = np.random.default_rng([61093, update + j * 17 + i, 7816])
            torch.manual_seed(int(rng.integers(2**31 - 1)))
            boot = rng.permutation(6)[:2] < 2
            context, logs = e.forward(
                context,
                data,
                i * 64,
                64,
                update,
                boot,
                backward=True,
                tap=get if grab else None,
            )
            # Complete the ordinary backward to release each retained graph. Do not take any optimizer step.
            e.opt.zero_grad(set_to_none=True)
        print(
            key,
            j,
            "current MB,peak MB",
            round(torch.cuda.memory_allocated() / 1.0e6),
            round(torch.cuda.max_memory_allocated() / 1.0e6),
            flush=True,
        )
        del data, context, logs
        gc.collect()
    assert len(stats) == (1 if proof else 36)
    assert start == A.identity(e)
    assert all(q.grad is None for q in [*e.net.parameters(), *e.head.parameters()])
    result = {}
    for k in stats[0]["data"]:
        motion, other, total, dot, error, repeated = np.array(
            [s["data"][k] for s in stats]
        ).T
        cosine = dot / np.maximum(motion * other, 1e-16)
        ratio = motion / np.maximum(other, 1e-16)
        result[k] = dict(
            spatial=np.median(motion),
            rest=np.median(other),
            total=np.median(total),
            ratio=np.quantile(ratio, [0.1, 0.5, 0.9]),
            cosine=np.quantile(cosine, [0.1, 0.5, 0.9]),
            aligned=int((dot > 0).sum()),
            error=error.max(),
            repeat=repeated.max(),
        )
    print(
        key,
        round(time.monotonic() - tic, 1),
        [
            (k, round(v["ratio"][1], 5), round(v["cosine"][1], 3))
            for k, v in result.items()
        ],
        flush=True,
    )
    return dict(
        checkpoint=stamp,
        measure=result,
        units=["spatial", "rest", "applied", "dot", "sum_error", "repeat_error"],
        observations=stats,
        source=sha(__file__),
    )


if __name__ == "__main__":
    assert GPU
    import stable

    torch.use_deterministic_algorithms(True)
    TR.pin_kernels()
    with stable.use():
        if sys.argv[1] == "test":
            a = one("restart", "reset", True)
            b = one("bridge", "lesson", True)
            q = one("development", "young", True)
            for k, z in a["observations"][0]["data"].items():
                v = b["observations"][0]["data"][k]
                assert np.array_equal(z[[0, 1, 3]], v[[0, 1, 3]])
                assert v[2] == v[0]
            save("teaching_check", dict(original=a, only=b, world=q))
        else:
            for k in sys.argv[2:]:
                result = one(sys.argv[1], k)
                save("pressure_" + sys.argv[1] + "-" + k, result)
                gc.collect()
