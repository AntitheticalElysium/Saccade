"""Can the same prospective query learn from one observed future only?"""

from .core import torch, np, sys, log, write, restore, save, measure, time, guard
from .dataset import branch, dataset
from .sweep import model, SEEDS, predict, rebuild, file
from .motor import targets
from copy import deepcopy
import torch.nn.functional as F

NAMES = ["sight:forecast_detach", "store:forecast_detach", "store"]


def windows(role, h=5):
    d = dataset(role, "actor")
    index = d["valid"][:, h - 1].nonzero()[:, 0]
    x = d["act"][index, :h].long().unsqueeze(1)
    r = d["reward"][index, :h].unsqueeze(1)
    geo = restore("camera")
    y = geo["delta"][targets(role)[index.numpy(), :h]]
    delta = np.diff(y, axis=1, prepend=np.zeros((len(y), 1, 2)))
    v = (delta[:, :, None, :] == geo["steps"]).all(-1)
    assert v.any(-1).all()
    z = dict(
        index=index,
        plans=x,
        r=r,
        step=torch.tensor(v.argmax(-1)).unsqueeze(1),
        total=(r * 0.997 ** torch.arange(h)).sum(2),
    )
    return d, z


def error(out, z, g):
    total, r, step, _ = out
    a = (total - z["total"][g]).square().mean()
    b = (r - z["r"][g]).square().mean()
    c = F.cross_entropy(step.flatten(0, 2), z["step"][g].flatten())
    return 0.25 * a + 0.5 * b + 0.08 * c


def fit(name, seed, dev, smoke):
    tic = time.monotonic()
    torch.manual_seed(seed)
    m = model(name).to(dev)
    tr, z = windows("train")
    va, w = windows("valid")
    order = torch.Generator().manual_seed(seed + 28)
    opt = torch.optim.AdamW(m.parameters(), lr=0.001, weight_decay=0.01)
    best = np.inf
    history = []

    def prune(b, dev):
        return {k: b[k].to(dev) for k in m.field.fields() + ["t"]}

    if smoke:
        z = {k: x[:3072] for k, x in z.items()}
        w = {k: x[:600] for k, x in w.items()}
    va = prune(va, dev)
    tr = prune(tr, "cpu")
    for j in range(1 if smoke else 16):
        m.train()
        costs = []
        for q in torch.randperm(len(z["index"]), generator=order).split(384):
            g = z["index"][q]
            if dev == "cuda":
                x = {k: v[g].to(dev) for k, v in tr.items()}
                g = torch.arange(len(g), device=dev)
            else:
                x = tr
            opt.zero_grad(set_to_none=True)
            pred = m(x, g, z["plans"][q].to(dev))
            obj = error(tuple(v.cpu() if v is not None else v for v in pred), z, q)
            obj.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            costs.append(obj.detach())
        y = predict(m, va, {k: v.to(dev) for k, v in w.items()}, bs=512)[0].cpu()
        risk = float((y - w["total"]).square().mean())
        history.append([j + 1, float(torch.stack(costs).mean()), risk])
        if risk < best:
            at = j
            best = risk
            key = deepcopy(m.state_dict())
        if j == 0 or j % 4 == 0:
            log(name, seed, history[-1], len(z["index"]), round(time.monotonic() - tic, 1))
        if j - at >= 4:
            break
    if not smoke:
        path = file(name, seed, "natural")
        temp = path.with_suffix(".tmp")
        torch.save(
            dict(
                state={k: v.cpu() for k, v in key.items()},
                best=at,
                history=history,
                time=time.monotonic() - tic,
            ),
            temp,
        )
        temp.replace(path)
        log("saved", name, seed, at + 1, best)


def grade(dev):
    summary = {}
    for tag in ["actions", "p", "q", "old", "5", "7"]:
        if tag == "actions":
            d, z = windows("dev")
            e = d["ep"][z["index"]].numpy()
        else:
            d = dataset("dev")
            z = branch("dev", tag)
            take = z["rows"][:, 2] == 0
            z = {k: v[take] for k, v in z.items()}
            e = z["rows"][:, 0].numpy()
        scores = {}
        for name in NAMES:
            values = []
            for seed in SEEDS:
                net = rebuild(name, seed, "natural", dev)
                q = {k: v.to(dev) for k, v in d.items() if k in net.field.fields() + ["t"]}
                r = predict(net, q, {k: z[k].to(dev) for k in ["plans", "index"]}, bs=128)[0]
                values.append(r.cpu().numpy())
                del q
            scores[name] = np.stack(values)
        save("nat_" + tag, ep=e, y=z["total"].numpy(), **scores)
        y = z["total"].numpy()
        if tag == "actions":
            values = {k: np.mean((v - y) ** 2, axis=(0, 2)) for k, v in scores.items()}
        else:
            values = {k: y[np.arange(len(y)), v.argmax(2)].mean(0) for k, v in scores.items()}
        report = {
            k: dict(
                primary=measure(e, v, y=values[NAMES[0]]),
                fixed=measure(e, v, y=values[NAMES[-1]]),
                uniform=measure(e, v, y=y.mean(1)) if tag != "actions" else None,
            )
            for k, v in values.items()
        }
        summary[tag] = report
        log(tag, report[NAMES[1]]["primary"])
    write("natural", summary)


if __name__ == "__main__":
    dev = "cuda" if "--gpu" in sys.argv else "cpu"
    if dev == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.26)
    smoke = "--smoke" in sys.argv
    if "--eval" not in sys.argv:
        for seed in SEEDS[:1] if smoke else SEEDS:
            for name in NAMES[:1] if smoke else NAMES:
                if smoke or not file(name, seed, "natural").exists():
                    guard()
                    fit(name, seed, dev, smoke)
    if not smoke and "--train" not in sys.argv:
        grade(dev)
