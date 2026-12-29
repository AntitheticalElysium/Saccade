"""The positions of both gradient and observation switches are verified on the actual world."""

from base30 import C, B, torch, TR, GPU, np, sha, save, HERE, check
import develop30 as A
import gc
from contextlib import nullcontext


def trial(agent):
    config = "restart.json" if agent == "reset" else "bridge.json"
    _, arm, _ = A.settings(config, agent)
    engine = A.Engine(arm)
    net, head = engine.net, engine.head
    d = C.block([(10, 7, "poor", 28439), (10, 1, "good", 28439)], total=64)

    def read(toggle, measure):
        layers = {}

        def capture(i, x):
            layers[i] = x.clone().detach()

        probes = [
            mod.register_forward_pre_hook(lambda m, x, i=i: capture(i, x[0]))
            for i, mod in enumerate(net.belief.norms)
        ]
        context = C.zeros(2, 64, net, C.DEV)
        torch.manual_seed(8070)
        metrics = {}

        def tap(scope, terms, total):
            if not measure:
                return

            def grad(loss):
                a, b = torch.autograd.grad(
                    loss,
                    (net.belief.mixers[-1].core.in_proj.weight, head.express.weight),
                    retain_graph=True,
                )
                return torch.cat((a.flatten(), b.flatten())).float()

            geom = grad(0.01 * terms["space"])
            main = grad(total)
            metrics["ratio"] = float((geom - main).norm() / geom.norm())
            metrics["norm"] = float(geom.norm())
            assert metrics["norm"] > 0

        try:
            _, logs = engine.forward(
                context,
                d,
                0,
                64,
                0,
                np.array([False, False]),
                backward=False,
                intervention=toggle,
                tap=tap,
            )
        finally:
            for p in probes:
                p.remove()
        return layers, {k: float(q) for k, q in logs.items()}, metrics

    info = A.identity(engine)
    x, a, _ = read("full", False)
    with torch.no_grad():
        # Layer test must not be made on the initially silent sensor.
        torch.manual_seed(20291)
        head.express.weight.normal_(std=0.01)
        head.listen.weight.normal_(std=0.025)
    c, no, _ = read("noinput", False)
    v, present, training = read("full", True)
    diff = [float((c[i].float() - v[i].float()).norm()) for i in range(6)]
    first = next(i for i, x in enumerate(diff) if x)
    assert first == (0 if agent in ("first", "together") else 3)
    assert torch.equal(c[first][:, 1::2], v[first][:, 1::2])
    assert (training["ratio"] < 1.0e-6) == (agent in ("together", "lesson")), training
    return dict(
        initial=info, loss=a, impact=diff, gradient=training, before=no, after=present
    )


def run():
    if GPU:
        import stable

        TR.pin_kernels()
        torch.use_deterministic_algorithms(True)
        guard = stable.use()
    else:
        guard = nullcontext()
    arms = {}
    with guard:
        for k in ["reset", "lesson", "first", "together"]:
            check()
            x = arms[k] = trial(k)
            print(k, x["gradient"], x["impact"], flush=True)
            gc.collect()
    ref = arms["reset"]
    for k, x in arms.items():
        assert (
            x["initial"] == ref["initial"]
            and x["loss"] == ref["loss"]
            and x["before"] == ref["before"]
        )
    for a, b in [("reset", "lesson"), ("first", "together")]:
        assert (
            arms[a]["after"] == arms[b]["after"]
            and arms[a]["impact"] == arms[b]["impact"]
        )
    save(
        "bridge_check" + ("" if GPU else "_cpu"),
        dict(code=sha(HERE / "interface30.py"), proof=sha(__file__), results=arms),
    )


if __name__ == "__main__":
    run()
