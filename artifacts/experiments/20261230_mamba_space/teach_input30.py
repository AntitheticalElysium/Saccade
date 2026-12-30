"""Two distinct tests of the unchanged calculation. No new parameters or inference path."""

from pathlib import Path
import math, sys, json, tempfile, gc
from contextlib import contextmanager
from unittest.mock import patch
from base30 import (
    D,
    E,
    C,
    M,
    B,
    F,
    TR,
    T,
    HERE,
    RUN,
    torch,
    np,
    save,
    sha,
    check,
    replacement,
    GPU,
)
import develop30 as A
import channel30 as G

BASE = A.make
RESOLUTION2 = 0.0001


def create(arm):
    net, cfg, head, opt = BASE(arm)
    if arm.name == "present":
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            torch.random.default_generator.manual_seed(arm.seed)
            cpu = F.Estimate(arm.mode, arm.power)
            torch.nn.init.kaiming_uniform_(cpu.listen.weight, a=math.sqrt(5))
            head.listen.weight.copy_(cpu.listen.weight)
    return net, cfg, head, opt


def excess(geo, valid):
    return geo - math.log(RESOLUTION2) * valid.any(-1).float().mean()


def balance(engine, geo, valid):
    if engine.arm.name != "weighted":
        return engine.arm.scale * geo
    # Ordinary Saccade harmonizer. The EMA and scale are optimizer state only.
    group = engine.opt.param_groups[-1]
    positive = excess(geo, valid)
    if not hasattr(engine, "spatial_scale"):
        engine.spatial_scale = M.Harmoniser(
            ["space"], engine.cfg["losses"]["harmoniser_rate"]
        ).to(geo.device)
        if "spatial_stats" in group:
            engine.spatial_scale.load_state_dict(group["spatial_stats"])
        group["spatial_stats"] = engine.spatial_scale.state_dict()
    term = engine.spatial_scale(dict(space=positive))
    if not hasattr(engine, "weight_trace"):
        engine.weight_trace = []
    engine.weight_trace.append(
        engine.spatial_scale.log_sigma[0].neg().exp().detach().clone()
    )
    return term


moved = replacement(
    A.Root.forward,
    [
        (
            "total = total + self.arm.scale * geo",
            "total = total + balance(self, geo, valid)",
        )
    ],
    balance=balance,
)


@contextmanager
def rules():
    with patch.object(A, "make", create), patch.object(A.Root, "forward", moved):
        yield


def math_test():
    torch.manual_seed(2460)
    maximum = 0.0
    for start in (0, 64, 512):
        n = start + 64
        field = (0.013 * torch.randn(2, 73, 2, 24)).requires_grad_()
        rate = (0.0003 * torch.rand(2, n)).requires_grad_()
        path = rate.cumsum(1)
        p = 0.2 * torch.randn(2, n, 3).cumsum(1)
        correct = p + 0.05 * torch.randn_like(p).cumsum(1)
        g = B.Update(field, path, 8, None, None, rate)
        raw, shift, target, var, valid = B.movement(g, p, correct)
        loss = excess(raw, valid)
        cell = (var / RESOLUTION2).log() + 3 * torch.log1p(
            (shift - target).square().sum(-1) / (4 * var)
        )
        assert cell.min() >= 0
        manual = (
            torch.where(valid, cell, 0).sum(-1) / valid.sum(-1).clamp_min(1)
        ).mean()
        maximum = max(maximum, float((manual - loss).detach().abs()))
        a = torch.autograd.grad(raw, (field, rate), retain_graph=True)
        b = torch.autograd.grad(loss, (field, rate))
        assert all(torch.equal(u, v) for u, v in zip(a, b))
    assert maximum < 0.00001
    return maximum


def init():
    def entry(k):
        _, a, _ = A.settings("weighting.json", k)
        model = A.Engine(a)
        info = A.identity(model)
        digest = {key: T.digest([p]) for key, p in model.head.named_parameters()}
        with torch.no_grad():
            v = model.head.listen.weight.detach().cpu().clone()
        assert (
            not model.head.express.weight.count_nonzero()
            and not model.head.mass[-1].weight.count_nonzero()
        )
        return info, digest, v

    with rules():
        a, da, w = entry("present")
        b, db, empty = entry("weighted")
    assert not empty.count_nonzero() and w.count_nonzero()
    diff = [k for k in da if da[k] != db[k]]
    assert diff == ["listen.weight"]
    assert all(a[k] == b[k] for k in ("sensor", "mamba", "world"))
    other = G.Candidate("pooled", 1381)
    assert torch.equal(w, other.head.listen.weight)
    return dict(present=a, weighted=b, only=diff)


def training(which, n=None):
    doc = json.loads((HERE / "weighting.json").read_text())
    assert sha(__file__) == doc["spec"]["training_code"]
    with rules():
        return A.train("weighting.json", which, n)


def smoke():
    TR.pin_kernels()
    report = init()
    with tempfile.TemporaryDirectory(dir=RUN) as tmp, patch.object(A, "RUN", Path(tmp)):
        e, first = training("weighted", 1)
        start = A.identity(e)
        path = Path(tmp) / "weighting-weighted/latest.pt"
        z = torch.load(path, map_location="cpu", weights_only=True)
        assert all(
            torch.equal(z["opt"]["param_groups"][-1]["spatial_stats"][tag], v.cpu())
            for tag, v in e.spatial_scale.state_dict().items()
        )
        initial = first[0]["first"]
        ref = json.loads((RUN / "restart-reset/trace.json").read_text())[0]["first"]
        assert all(
            initial[k] == ref[k]
            for k in (
                "g1",
                "tsp",
                "reward",
                "reward_forecast",
                "space",
                "scale",
                "field",
            )
        )
        del e
        gc.collect()
        e, second = training("weighted", 2)
        resumed = A.identity(e)
        end = second[1]["last"]
        val = e.spatial_scale.mu.cpu()
        del e
        gc.collect()
    with tempfile.TemporaryDirectory(dir=RUN) as tmp, patch.object(A, "RUN", Path(tmp)):
        e, both = training("weighted", 2)
        assert (
            A.identity(e) == resumed
            and both[1]["last"] == end
            and torch.equal(val, e.spatial_scale.mu.cpu())
        )
    report.update(
        code=sha(__file__),
        numerical=math_test(),
        after=start,
        restarted=resumed,
        matched=True,
        ema=val,
        recipe=sha(HERE / "weighting.json"),
    )
    save("weight_preflight", report)


if __name__ == "__main__":
    if sys.argv[1] == "math":
        save(
            "weight_math",
            dict(source=sha(__file__), maximum=math_test(), initial=init()),
        )
    elif sys.argv[1] == "check":
        assert GPU
        smoke()
    else:
        assert GPU
        k = sys.argv[1]
        report = json.loads((HERE / "weight_preflight.json").read_text())
        assert (
            k in ("weighted", "present")
            and report["code"] == sha(__file__)
            and report["recipe"] == sha(HERE / "weighting.json")
        )
        e, log = training(k)
        activity = (
            torch.stack(e.weight_trace).view(-1, 3).mean(1).cpu().numpy()
            if k == "weighted"
            else np.array([e.arm.scale])
        )
        save(
            "scale_" + k,
            dict(
                log=activity,
                code=sha(__file__),
                rows=len(log),
                last=sha(RUN / ("weighting-" + k) / "latest.pt"),
            ),
        )
