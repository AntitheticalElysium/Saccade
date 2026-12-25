"""Matched readout optimization and simulator-blind checkpoint selection on independent TRAIN games."""

from .common import OUT, guard, log, np, save, torch
from .models import Readout
from .dataset import read
import time
import sys
from copy import deepcopy
from torch.nn import functional as F

MOTION = ["command", "perception", "belief", "post", "postcmd", "perbelief", "world", "joint", "fusion"]
MOTOR = ["belief", "raw", "empty", "world"]
SEEDS = [16201, 16202, 16203]


def vocabulary(d):
    return torch.unique(d["movement"], dim=0)


def prepare(d, code):
    hit = (d["movement"][:, None] == code[None]).all(-1)
    assert hit.any(1).all()
    d["class"] = hit.long().argmax(1)


def get(model, d, j, sub=None):
    inputs = model.inputs(d, j, sub)
    return model(inputs, d["target"][j] if not model.motor else None)


@torch.no_grad()
def predict(model, d, sub=None):
    model.eval()
    return torch.cat([get(model, d, j, sub) for j in torch.arange(len(d["b"])).split(256)])


def objective(model, z, d, j):
    if not model.motor:
        return F.cross_entropy(z, d["class"][j])
    target = d["actions"][j]
    mask = d["mask"][j]
    return F.cross_entropy(z[mask], target[mask])


def quality(model, d, z):
    if model.motor:
        mask = d["expert"]
        return F.cross_entropy(z[mask, 0], d["target"][mask]).item()
    return F.cross_entropy(z, d["class"]).item()


def location(kind, name, seed):
    return OUT / f"{kind}_{name}_{seed}.pt"


def rebuild(kind, name, seed):
    f = torch.load(location(kind, name, seed), map_location="cpu", weights_only=True)
    net = Readout(name, 17 if kind == "motor" else len(f["code"]), kind == "motor")
    net.load_state_dict(f["state"])
    return net.eval().requires_grad_(False)


def train(kind, name, seed, d, val, code, epochs, quick):
    start = time.monotonic()
    motor = kind == "motor"
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed + 1100)
    model = Readout(name, 17 if motor else len(code), motor)
    opt = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.001)
    best = None
    metric = float("inf")
    rows = []
    n = len(d["b"])
    for epoch in range(epochs):
        model.train()
        tl = []
        for j in torch.randperm(n, generator=rng).split(256):
            if motor and not d["mask"][j].any():
                continue
            pred = get(model, d, j)
            loss = objective(model, pred, d, j)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            tl.append(float(loss.detach()))
        scores = predict(model, val)
        q = quality(model, val, scores)
        rows.append([epoch + 1, float(np.mean(tl)), q])
        if q < metric:
            metric = q
            best = deepcopy(model.state_dict())
            which = epoch + 1
        if epoch + 1 >= which + 4:
            break
    model.load_state_dict(best)
    duration = time.monotonic() - start
    log(kind, name, seed, "best", which, round(metric, 5), "seconds", round(duration, 2))
    if not quick:
        torch.save(
            dict(
                state=best,
                code=code,
                epochs=rows,
                best=which,
                time=duration,
                npars=sum(z.numel() for z in model.parameters()),
            ),
            location(kind, name, seed),
        )
    return model


def run(kind, names, quick=False):
    if quick:
        d = read("dev", 6)
        val = read("dev", 8)
        dev = d
    else:
        d = read("train")
        val = read("val")
        dev = read("dev")
        assert not set(d["episode"].tolist()) & set(val["episode"].tolist())
    code = vocabulary(d)
    for t in [d, val, dev]:
        prepare(t, code)
    cases = (["direct"] if names == ["direct"] else MOTOR) if kind == "motor" else MOTION
    seeds = SEEDS if kind == "motor" else SEEDS[:2]
    if quick:
        seeds = seeds[:1]
    for seed in seeds:
        for name in cases:
            if names and name not in names:
                continue
            if not quick and (OUT / f"{kind}_{name}_{seed}.npz").exists():
                continue
            guard()
            if not quick and location(kind, name, seed).exists():
                head = rebuild(kind, name, seed)
            else:
                head = train(
                    kind, name, seed, d, val, code, 2 if quick else 24 if kind == "motion" else 14, quick
                )
            z = predict(head, dev)
            result = dict(pred=z.numpy())
            if head.noise or name == "direct":
                for key in ["world", "empty", "foreign"]:
                    result[key] = predict(head, dev, key).numpy()
            if not quick:
                save(f"{kind}_{name}_{seed}", **result)


if __name__ == "__main__":
    run(sys.argv[1], [n for n in sys.argv[2:] if not n.startswith("--")], "--smoke" in sys.argv)
