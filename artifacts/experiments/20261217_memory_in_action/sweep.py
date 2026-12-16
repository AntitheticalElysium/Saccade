"""Policy-independent, actual engine comparisons. Causal prefix access. All calibration happens on TRAIN."""

from .core import RUN, np, torch, write, save, sys, log, time, guard
from .readers import Sweep
from .dataset import dataset, branch
from copy import deepcopy

SEEDS = (7731, 7732, 7733)
PRIME = (
    "sight",
    "store",
    "old",
    "new",
    "mean",
    "first",
    "store:parallel",
    "store:forecast",
    "store:none",
    "sight:forecast",
    "store:forecast_detach",
)


def centered(x):
    return x - x.mean(-1, keepdim=True)


def prepare(role, source, dev, limit=None):
    d = dataset(role, limit=limit)
    keys = Sweep(source).field.fields() + ["t"]
    return {k: d[k].to(dev) for k in keys}


def push(y, dev):
    return {k: v.to(dev) for k, v in y.items()}


def loss(o, z, g):
    total, r, step, _ = o
    y = total - z["total"][g]
    move = (z["step"][g] * step.log_softmax(-1)).sum(-1)
    return (
        centered(y).square().mean()
        + 0.25 * y.square().mean()
        + 0.5 * (r - z["r"][g]).square().mean()
        - 0.08 * move.mean()
    )


def file(name, seed, task):
    return RUN / f"sweep_{task}_{name}_{seed}.pt"


def model(name):
    key, *mode = name.split(":")
    return Sweep(key, mode[0] if mode else "fixed")


def rebuild(name, seed, task, dev):
    m = model(name)
    x = torch.load(file(name, seed, task), map_location="cpu", weights_only=True)
    m.load_state_dict(x["state"])
    return m.eval().requires_grad_(False).to(dev)


@torch.no_grad()
def predict(m, d, z, condition="full", details=False, bs=128):
    m.eval()
    takes = torch.arange(len(z["index"]), device=d["p"].device)
    out = []
    for g in takes.split(bs):
        x = m(d, z["index"][g], z["plans"][g], condition, details)
        out.append([q for q in x if q is not None])
    return [torch.cat(v) for v in zip(*out)]


def train(name, seed, task, tr, va, y, v, smoke=False):
    tic = time.monotonic()
    device = tr["p"].device
    torch.manual_seed(seed)
    gen = torch.Generator(device=device).manual_seed(seed + 28)
    m = model(name).to(device)
    opt = torch.optim.AdamW(m.parameters(), lr=0.001, weight_decay=0.01)
    hist = []
    best = 1e9
    for j in range(2 if smoke else 18):
        m.train()
        cost = []
        for g in torch.randperm(len(y["index"]), generator=gen, device=device).split(128):
            opt.zero_grad(set_to_none=True)
            pred = m(tr, y["index"][g], y["plans"][g])
            obj = loss(pred, y, g)
            obj.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            cost.append(obj.detach())
        val = predict(m, va, v)[0]
        mse = centered(val - v["total"]).square().mean().item()
        pay = v["total"].gather(1, val.argmax(1, keepdim=True))[:, 0]
        row = [
            j + 1,
            float(torch.stack(cost).mean()),
            mse,
            float(pay[v["rows"][:, 2] == 0].mean()),
            float(pay.mean()),
        ]
        hist.append(row)
        if mse < best:
            best = mse
            at = j
            w = deepcopy(m.state_dict())
            preds = val.cpu().numpy()
        if j == 0:
            log("first", name, seed, row, round(time.monotonic() - tic, 2))
        if j - at >= 4:
            break
    log("best", task, name, seed, hist[at], round(time.monotonic() - tic, 1))
    if smoke:
        return
    dest = file(name, seed, task)
    tmp = dest.with_suffix(".tmp")
    torch.save(
        dict(state={k: v.cpu() for k, v in w.items()}, best=at, history=hist, time=time.monotonic() - tic),
        tmp,
    )
    save(dest.stem + "_valid", pred=preds)
    tmp.replace(dest)


def run(task, names, dev, smoke=False):
    y = push(branch("valid" if smoke else "train", task), dev)
    v = push(branch("valid", task), dev)
    if smoke:
        y = {k: x[:256] for k, x in y.items()}
    for seed in SEEDS[:1] if smoke else SEEDS:
        for name in names:
            if file(name, seed, task).exists() and not smoke:
                continue
            guard()
            source = name.split(":")[0]
            tr = prepare("valid" if smoke else "train", source, dev)
            va = prepare("valid", source, dev)
            train(name, seed, task, tr, va, y, v, smoke)
            del tr, va


def select(task, names):
    scores = {}
    for name in names:
        values = []
        for seed in SEEDS:
            ck = torch.load(file(name, seed, task), map_location="cpu", weights_only=True)
            h = ck["history"][ck["best"]]
            values.append([*h, ck["time"]])
        scores[name] = np.array(values)
        log(task, name, np.mean(values, 0).round(5))

    def rank(n):
        return scores[n][:, 3].mean()

    ref = max([k for k in names if k.startswith("sight")], key=rank)
    other = max([k for k in names if not k.startswith("sight")], key=rank)
    write("selection_" + task, dict(cases=scores, visible=ref, winner=other))
    log("calibration", ref, other)


def evaluate(task, names, dev, targets=("old", "5", "7")):
    for tag in targets:
        z = push(branch("dev", tag, False), dev)
        for name in names:
            key = f"pred_{task}_{tag}_{name}"
            if (RUN / (key + ".npz")).exists():
                continue
            d = prepare("dev", name.split(":")[0], dev)
            values = {}
            for seed in SEEDS:
                m = rebuild(name, seed, task, dev)
                for kind in (
                    ["full"]
                    if name.startswith("sight")
                    else ["full", "empty", "wrong", "swap", "screen", "hidden", "blank"]
                ):
                    u, r, delta = predict(m, d, z, kind)
                    values.setdefault(kind, []).append(u.cpu().numpy())
                    if kind == "full":
                        values.setdefault("move", []).append(delta.argmax(-1).cpu().numpy().astype("i1"))
                        values.setdefault("rewards", []).append(r.cpu().numpy())
            save(key, **{k: np.stack(v) for k, v in values.items()})
            del d
            log("graded", tag, name)


def main():
    device = "cpu" if "--cpu" in sys.argv else "cuda"
    task = sys.argv[2]
    names = [k for k in sys.argv[3:] if not k.startswith("--")] or list(PRIME)
    if sys.argv[1] == "train":
        run(task, names, device, "--smoke" in sys.argv)
        return
    if sys.argv[1] == "select":
        select(task, names)
        return
    if sys.argv[1] == "test":
        evaluate(task, names, device, ("old",) if "--old" in sys.argv else ("old", "5", "7"))


if __name__ == "__main__":
    main()
