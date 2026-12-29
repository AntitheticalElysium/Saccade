"""Block one derivative. All estimates, camera inputs and ordinary recurrent objectives remain."""

from contextlib import nullcontext
from unittest.mock import patch
import gc
import json
import sys
from base29 import torch, np, save, sha, HERE, replacement, TR, GPU
import training29 as T
import core29 as C
from sharing29 import check

edge = replacement(
    C.Route.state,
    [
        (
            "self.carry, self.data, self.sense, hidden, deny=",
            "self.carry, self.data, self.sense, hidden.detach(), deny=",
        )
    ],
)


def settings(file):
    spec = json.loads((HERE / file).read_text())
    spec["label"] = "readout" if file == "study.json" else "readout_second"
    spec["spec"]["projection_credit"] = dict(block_at="head.predict", source=sha(__file__))
    spec["arms"] = {"joint": {}}
    return spec


def switches(off):
    return patch.object(C.Route, "state", edge) if off else nullcontext()


def probe(off):
    check()
    config = settings("study.json")
    engine = C.Engine(C.Arm("joint", **config["base"]))
    init = T.brief(engine)
    batch = C.block([(10, 6, "poor", 28439), (10, 9, "good", 28439)], total=80)
    ctx = C.zeros(2, 80, engine.net, C.DEV)
    gen = np.random.default_rng(32)
    # Nonzero weights exercising both branches, before any optimization.
    torch.manual_seed(63)
    for l in (engine.head.change[-1], engine.head.mass[-1], engine.head.listen):
        torch.nn.init.normal_(l.weight, std=0.018)
    result = dict(start=init, probe=T.brief(engine))

    def tap(bridge, terms, total):
        result["objective"] = {k: float(v.detach()) for k, v in terms.items()}
        result["state"] = T.digest([bridge.shift, bridge.var, bridge.heard.float()])
        net = bridge.model.belief
        named = dict(
            percept=bridge.heard,
            final=net.mixers[-1].core.in_proj.weight,
            first=net.mixers[0].core.in_proj.weight,
            motion=bridge.head.change[-1].weight,
            risk=bridge.head.mass[-1].weight,
            input=bridge.head.listen.weight,
        )

        def derivative(loss):
            z = torch.autograd.grad(loss, tuple(named.values()), allow_unused=True, retain_graph=True)
            return {k: None if d is None else float(d.float().norm()) for k, d in zip(named, z)}

        result["credit"] = {
            k: derivative(v)
            for k, v in (
                ("teacher", terms["space"]),
                ("image", terms["g1"]),
                ("outcome", terms["reward_forecast"]),
                ("all", total),
            )
        }

    with switches(off):
        for step in (0, 1):
            torch.manual_seed(int(gen.integers(2**31 - 1)))
            ctx, _ = engine.forward(
                ctx,
                batch,
                step * 40,
                40,
                step,
                np.array([True, False]),
                tap=tap if step else None,
                backward=bool(step),
            )
    result["weights"] = T.brief(engine)
    return result


def verify():
    if GPU:
        import stable

        TR.pin_kernels()
        torch.use_deterministic_algorithms(True)
    with stable.use() if GPU else nullcontext():
        a = probe(False)
        gc.collect()
        b = probe(True)
    for tag in ("objective", "state", "weights", "start", "probe"):
        assert a[tag] == b[tag], tag
    assert a["weights"] == a["probe"]
    x, y = a["credit"], b["credit"]
    for path in ("teacher", "image"):
        assert y[path]["percept"] is None and x[path]["percept"] > 0
        for k in ("motion", "risk"):
            assert x[path][k] == y[path][k] > 0
    for k in ("first", "final", "input"):
        assert x["teacher"][k] > 0 and y["teacher"][k] is None
        assert min(x["image"][k], y["image"][k]) > 0
        assert x["outcome"][k] == y["outcome"][k] > 0
    data = dict(unblocked=a, blocked=b, code=sha(__file__), verified=True)
    print("equal forward, teacher", x["teacher"], y["teacher"], flush=True)
    print("image", x["image"], y["image"], flush=True)
    save("readout_proof_" + C.DEV.type, data)


def run(file):
    cfg = json.loads((HERE / file).read_text())
    assert cfg == settings("study.json" if file == "readout.json" else "repeat.json")
    proof = json.loads((HERE / "readout_proof_cuda.json").read_text())
    assert proof["code"] == sha(__file__) and proof["verified"]
    with switches(True):
        T.run(C.Arm("joint", **cfg["base"]), cfg["spec"], cfg["label"], keep=cfg["keep"])


if __name__ == "__main__":
    if sys.argv[1] == "test":
        save("readout", settings("study.json"))
        verify()
    elif sys.argv[1] == "second":
        save("readout_second", settings("repeat.json"))
    else:
        run(sys.argv[1])
