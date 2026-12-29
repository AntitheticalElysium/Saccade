"""Matched developmental experiments. Reuse the pinned exposure, flags and optimizer loop; no changes to the model package."""

import json, sys, gc
from pathlib import Path
from dataclasses import dataclass, asdict
from unittest.mock import patch
from contextlib import contextmanager, nullcontext
from copy import deepcopy

from base30 import (
    C,
    B,
    D,
    T,
    E,
    M,
    F,
    R,
    TR,
    torch,
    np,
    sha,
    save,
    check,
    GPU,
    HERE,
    RUN,
    OLD,
    replacement,
)


@dataclass(frozen=True)
class Arm(C.Arm):
    start: str = "mature"
    cells: int = 64
    initial: int = 40017
    ramp: int = 96
    interface: str = "original"


def sources():
    files = ("base30.py", "develop30.py", "read30.py", "generate30.py", "pixel30.py", "gpu.sh")
    return {k: sha(HERE / k) for k in files}


def fresh(cfg, arm):
    book = deepcopy(cfg)
    book["belief"]["d_state"] = arm.cells
    torch.manual_seed(arm.initial)
    new = M.M0(book)
    # For the size control, initialize all unchanged parameters from the same tensors.
    if arm.cells != 64:
        torch.manual_seed(arm.initial)
        ref = M.M0(cfg)
        stable = {
            k: v for k, v in ref.named_parameters() if dict(new.named_parameters())[k].shape == v.shape
        }
        new.load_state_dict(stable, strict=False)
        del ref
    return new, book


def make(arm):
    assert arm.start in ("mature", "fresh", "world")
    dev = C.DEV
    parent, cfg, old = C.constants(arm.seed)
    if arm.start != "mature":
        young, recipe = fresh(cfg, arm)
        if arm.start == "world":
            # The two possible values of a binary reward map to their train-split values for sampling.
            # No trained parameters or moments pass into this variant.
            with torch.no_grad():
                known = torch.tensor([0.0, 1.0])
                young.outcome.bin_value[young.outcome.bin_of(known)] = known
            net = young.train().to(dev)
        else:
            net = parent
            net.belief = young.belief.to(dev)
            net.belief.recollection.fields = [net.denoiser.place.fields]
            net.cfg = recipe
            del young
        cfg = recipe
    else:
        assert arm.cells == 64
        net = parent
    del old, parent
    net.belief.requires_grad_(True).train()
    net.denoiser.checkpoint = bool(GPU)
    net.denoiser.train(bool(GPU))
    if arm.start != "world":
        net.denoiser.place.fields.watching = False
        net.denoiser.place.fields.asked_by = lambda who: nullcontext()
        net.harmoniser.eval()
        assert all(v.requires_grad == k.startswith("belief.") for k, v in net.named_parameters())
    assert net.belief.recollection.fields[0] is net.denoiser.place.fields
    torch.manual_seed(arm.seed)
    if arm.interface == "original":
        head = F.Estimate(arm.mode, arm.power)
    else:
        from interface30 import build

        head = build(arm)
    head = head.to(dev)
    main = []
    for g in net.param_groups():
        ids = [z for z in g["params"] if z.requires_grad]
        if ids:
            main.append(dict(g, params=ids))
    o = cfg["optimizer"]
    opt = torch.optim.AdamW(main, lr=arm.base_rate, betas=tuple(o["betas"]), eps=o["eps"])
    opt.add_param_group(dict(params=list(head.parameters()), lr=arm.lr, weight_decay=0.001))
    return net, cfg, head, opt


Root = C.Engine

# With trainable pixels we keep AP1.6's two streams. The first affects the perceptual prediction.
# The second has detached sensory tokens. It determines the post-percept state used by the spatial estimate.
# Intervening on the estimate thus cannot teach the encoder to encode the reference movement.
world_forward = replacement(
    C.Engine.forward,
    [
        ("15625 + update", "update"),
        (
            "total = net.harmoniser(TR.groups(terms))",
            "total = net.harmoniser(TR.groups(terms)) + terms['noise'] + terms['movement'] + terms['distance']",
        ),
        (
            "scope = Route(net, head, self.arm, spatial, old, intervention)",
            "scope = Route(net, head, self.arm, spatial, old, intervention, backend=self.backend)",
        ),
    ],
)


class Engine(Root):
    def __init__(self, arm):
        self.arm = arm
        self.net, self.cfg, self.head, self.opt = make(arm)
        self.world = arm.start == "world"
        self.loss = TR.p1_losses if self.world else C.one_pass()
        if self.world and GPU:
            import read30 as backend
        else:
            backend = None
        self.backend = backend
        print("model start", arm.name, arm.start, arm.cells, identity(self), flush=True)

    def forward(self, context, data, start, length, update, boot, **kwargs):
        for group in self.opt.param_groups[:-1]:
            factor = min(1.0, (update + 1) / max(1, self.arm.ramp))
            group["lr"] = self.arm.base_rate * group["lr_scale"] * factor
        if self.world:
            fields = self.net.denoiser.place.fields
            fields.watching = True
            fields.join(update * 384)
            out = world_forward(self, context, data, start, length, update, boot, **kwargs)
            fields.felt.clear()
            return out
        return super().forward(context, data, start, length, update, boot, **kwargs)

    def step(self):
        if self.world:
            self.net.denoiser.place.fields.publish()
        main = torch.nn.utils.clip_grad_norm_(self.net.parameters(), 1.0, error_if_nonfinite=True)
        extra = torch.nn.utils.clip_grad_norm_(self.head.parameters(), 1.0, error_if_nonfinite=True)
        self.opt.step()
        self.opt.zero_grad(set_to_none=True)
        return main, extra


def identity(e):
    stats = {}
    for name, mod in [
        ("mamba", e.net.belief),
        ("head", e.head),
        ("sensor", e.net.perception),
        ("world", e.net.denoiser),
    ]:
        stats[name] = (
            sum(z.numel() for z in mod.parameters() if z.requires_grad),
            T.digest(mod.parameters()),
        )
    return stats


def write_ck(path, sig, k, engine, lines):
    net = engine.net if engine.world else engine.net.belief
    item = dict(
        signature=sig,
        completed=k,
        state=net.state_dict(),
        head=engine.head.state_dict(),
        opt=engine.opt.state_dict(),
        trace=lines,
    )
    temp = path.with_suffix(".writing")
    torch.save(item, temp)
    temp.replace(path)


def restore(path, sig, e):
    if not path.is_file():
        return 0, []
    z = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    assert sig == z["signature"]
    net = e.net if e.world else e.net.belief
    net.load_state_dict(z["state"])
    e.head.load_state_dict(z["head"])
    e.opt.load_state_dict(z["opt"])
    return z["completed"], z["trace"]


def settings(file, agent):
    doc = json.loads((HERE / file).read_text())
    spec = doc["spec"]
    spec["implementation"] = sources()
    arm = Arm(name=agent, **{**doc["base"], **doc["arms"][agent]})
    if arm.interface != "original":
        spec["implementation"]["interface30.py"] = sha(HERE / "interface30.py")
    if spec.get("extra"):
        for key in ("experience30.py", "experience.json"):
            spec["implementation"][key] = sha(HERE / key)
    return doc, arm, spec


def verify_spec(arm, spec):
    assert all(sha(HERE / f) == s for f, s in spec["implementation"].items())
    return sig0(arm, spec)


sig0 = T.signature


def train(file, key, stop=None):
    doc, arm, spec = settings(file, key)
    outer = nullcontext()
    if spec.get("extra"):
        import experience30 as X

        inputs = json.loads((HERE / "experience.json").read_text())
        assert inputs["source"] == sha(HERE / "experience30.py")
        assert all(sha(X.path(i, m)) == inputs["sets"][str(i)][m] for i in X.LATER for m in X.MODES)
        outer = X.more()
    with (
        outer,
        patch.object(C, "Engine", Engine),
        patch.object(T, "RUN", RUN),
        patch.object(T, "store", write_ck),
        patch.object(T, "recover", restore),
        patch.object(T, "signature", verify_spec),
    ):
        return T.run(arm, spec, doc["label"], stop, doc.get("keep", ()))


def model(file, key, step=None):
    doc, arm, spec = settings(file, key)
    path = RUN / (doc["label"] + "-" + key) / ("latest.pt" if step is None else f"end-{step}.pt")
    state = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    assert verify_spec(arm, spec) == state["signature"] and state["completed"] == (step or spec["groups"])
    net, _, head, opt = make(arm)
    del opt
    target = net if arm.start == "world" else net.belief
    target.load_state_dict(state["state"])
    net.eval().requires_grad_(False)
    net.denoiser.place.fields.watching = False
    head.load_state_dict(state["head"])
    head.eval().requires_grad_(False)
    return net, head, arm, sha(path)


if __name__ == "__main__":
    train(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else None)
