"""Check the gradient addition against a literal graph through a previous weight copy in AP1.6."""

import copy
import gc
from contextlib import nullcontext
from unittest.mock import patch
from base29 import TR, GPU, torch, np, save, sha, HERE
import core29 as C
import eligible29 as O
import delay29 as D
import training29 as T
from sharing29 import check


def grads(what):
    return {k: v.grad.detach().clone() for k, v in what.named_parameters() if v.grad is not None}


def vector(g):
    return torch.cat([v.flatten() for k, v in sorted(g.items())])


def sample(version):
    check()
    engine = (D.Engine if version == "deferred" else C.Engine)(C.Arm("joint", power=1))
    wanted = O.flags(engine.head)
    width = 32 if GPU else 16
    data = C.block([(10, 3, "poor", 28439), (10, 11, "clean", 28439)], total=width * 2)
    first = copy.deepcopy(engine.head)
    ctx = C.zeros(2, width * 2, engine.net, C.DEV)
    trace = []
    observed = []

    def record(bridge, *_):
        observed.append((bridge.data["body"].detach(), bridge.heard.detach().float()))

    for k in range(2):
        torch.manual_seed(4907 + k)
        if version == "literal" and k:
            old = O.compute(first, *observed[0])[0].cumsum(1)
            assert torch.equal(ctx[-1].path, old.detach())
            ctx = (*ctx[:-1], C.B.Carry(ctx[-1].h, old))
        ctx, logs = engine.forward(
            ctx, data, width * k, width, k, np.array([True, False]), divisor=3, tap=record
        )
        h = grads(engine.head)
        if version == "literal" and k:
            previous = grads(first)
            assert set(previous) == wanted
            for name in previous:
                h[name].add_(previous[name])
        h0 = {s: v for s, v in h.items() if s not in wanted}
        parts = {s: v for s, v in h.items() if s in wanted}
        assert set(parts) == wanted
        after = torch.cat([ctx[-1].h.flatten(), ctx[-1].path.flatten()])
        trace.append(
            dict(
                forward=T.digest(
                    [*list(logs.values())[: len(logs) - (2 if version == "deferred" else 0)], after]
                ),
                belief=T.digest(grads(engine.net.belief).values()),
                rest=T.digest(h0.values()),
                risk=vector(parts).cpu(),
                grad=float(logs.get("deferred_norm", 0)),
            )
        )
        if not k:
            engine.step()
    if version == "deferred":
        assert len(engine.history) == 1
        del ctx
        gc.collect()
        assert len(engine.history) == 0
    return trace


def prove():
    if GPU:
        TR.pin_kernels()
        import stable

        torch.use_deterministic_algorithms(True)
    with stable.use() if GPU else nullcontext():
        near = sample("near")
        actual = sample("deferred")
        literal = sample("literal")
    observed = []
    for i in range(2):
        same = {k: near[i][k] == actual[i][k] == literal[i][k] for k in ("forward", "belief", "rest")}
        assert all(same.values()), same
        err = float((actual[i]["risk"] - literal[i]["risk"]).norm() / literal[i]["risk"].norm())
        extra = float((actual[i]["risk"] - near[i]["risk"]).norm())
        assert err < 1.0e-5 and np.isclose(extra, actual[i]["grad"], rtol=1.0e-5, atol=1.0e-9)
        assert (i == 0 and err == extra == 0) or (i == 1 and extra > 0)
        observed.append(dict(same=same, error=err, added=extra, measured=actual[i]["grad"]))
    print("Gradient", observed, flush=True)
    # The standard restart test exercises two independent groups and an instrumented objective.
    name = "delayed_resume_" + C.DEV.type
    with (
        patch.object(C, "Engine", D.Engine),
        patch.object(
            T,
            "save",
            lambda key, data, *a: save(name if key == "resume_" + C.DEV.type else key, data, *a),
        ),
    ):
        T.smoke()
    import json

    result = json.loads((HERE / (name + ".json")).read_text())
    assert result["monitor"] and result["unchanged"]
    save(
        "delayed_exact_" + C.DEV.type,
        dict(sources=D.sources(), code=sha(__file__), verified=True, observed=observed),
    )


if __name__ == "__main__":
    prove()
