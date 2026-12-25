"""Evaluation-only surface readout. Can a physically revisited site be identified from the stored view?"""

from .core import P, S, np, torch, restore, save, write, measure, log, RUN
from .dataset import dataset
from importlib import import_module
from copy import deepcopy
from torch import nn
import torch.nn.functional as F

MODES = ("first", "old", "mean", "store", "p")


def panel(role):
    dev = role == "dev"
    eps, L, src, _ = import_module(P + ".panels").labels(dev)
    d = dataset(role, "actor")
    geo = restore("camera")
    ix = (geo["delta"][:, None] == geo["offset"]).all(-1)
    cells = geo["cells"]
    keys = ix.argmax(0)
    assert ix.sum(0).min() == 1
    dur = d["t"].numpy()[:, None] - d["new_time"].numpy()[:, keys]
    have = d["new_time"].numpy()[:, keys] >= 0
    row, j = np.where((dur > 8) & have)
    new = d["new_time"].numpy()[row, keys[j]]
    old = d["old_time"].numpy()[row, keys[j]]
    assert np.array_equal(new, old)
    first = d["first_time"].numpy()[row, keys[j]]
    e = d["ep"].numpy()[row]
    s = src[e] + d["t"].numpy()[row]
    p = L["s_pos"].astype(int)
    pos = p[s] + geo["offset"][j]
    f = np.load(S.LABELS / ("s0_dev_labels.npz" if dev else "s0_train_labels.npz"))

    def clear(s):
        slot = pos - p[s]
        assert (abs(slot) <= [3, 4]).all()
        mask = ((pos >= 0) & (pos < 64)).all(1) & slot.any(1)
        for k in ("zombies", "skeletons", "arrows", "cows"):
            loc = f["s_" + k + "_p"][s]
            active = f["s_" + k + "_m"][s]
            mask &= ~((loc == pos[:, None]).all(2) & active).any(1)
        return mask, L["s_view"][s, 3 + slot[:, 0], 4 + slot[:, 1]].astype(int)

    ok, now = clear(s)
    initial, y0 = clear(src[e] + first)
    earlier, y1 = clear(src[e] + old)
    keep = np.where(ok & earlier & initial)[0]
    out = dict(
        row=row[keep],
        col=keys[j[keep]],
        cell=cells[j[keep]],
        ep=e[keep],
        start=y0[keep],
        end=y1[keep],
        label=now[keep],
        delay=dur[row[keep], j[keep]],
        gap=d["t"].numpy()[row[keep]],
        count=d["count"].numpy()[row[keep], keys[j[keep]]],
    )
    save("fresh_" + role, **out)
    log(
        role,
        len(out["ep"]),
        len(set(out["ep"])),
        int(((out["start"] != out["end"]) & (out["end"] == out["label"])).sum()),
    )


def get(role, name):
    z = restore("fresh_" + role)
    d = dataset(role, "actor")
    x = d[name][z["row"], z["col" if name != "p" else "cell"]].float()
    return x, torch.tensor(z["label"])


def fit(name, seed, return_model=False):
    torch.manual_seed(seed)
    x, y = get("train", name)
    xv, yv = get("valid", name)
    model = nn.Sequential(
        nn.LayerNorm(x.shape[1]),
        nn.Linear(x.shape[1], 96),
        nn.GELU(),
        nn.Linear(96, 64),
        nn.GELU(),
        nn.Linear(64, 17),
    )
    opt = torch.optim.AdamW(model.parameters(), lr=0.002)
    best = 1e9
    at = 0
    for j in range(18):
        for i in torch.randperm(len(y)).split(512):
            opt.zero_grad(set_to_none=True)
            F.cross_entropy(model(x[i]), y[i]).backward()
            opt.step()
        with torch.no_grad():
            cost = float(F.cross_entropy(model(xv), yv))
            if cost < best:
                best = cost
                keep = deepcopy(model.state_dict())
                at = j
            if j - at >= 4:
                break
    model.load_state_dict(keep)
    if return_model:
        return model.eval().requires_grad_(False)
    with torch.no_grad():
        return model(get("dev", name)[0]).softmax(1).numpy()


def report():
    z = restore("fresh_dev")
    e = z["ep"]
    prev = z["end"] == z["label"]
    diff = z["start"] != z["end"]
    current = z["label"]
    masks = dict(
        all=e >= 0,
        stable=prev & ~diff,
        changed_visible=prev & diff,
        changed_unseen=~prev,
        late=z["gap"] >= 148,
        long=z["delay"] >= 64,
    )
    all_ = {k: restore("probe_" + k)["pred"] for k in MODES}
    out = {}
    for name, probs in all_.items():
        hit = (probs.argmax(2) == current).mean(0)
        ref = (all_["store"].argmax(2) == current).mean(0)
        out[name] = {k: measure(e, hit, sel, ref) for k, sel in masks.items()}
        log(name, [(k, t["n"], round(t["mean"], 5)) for k, t in out[name].items() if t])
    write("fresh", out)


if __name__ == "__main__":
    for role in ["train", "valid", "dev"]:
        if not (RUN / f"fresh_{role}.npz").exists():
            panel(role)
    for k in MODES:
        if not (RUN / f"probe_{k}.npz").exists():
            save("probe_" + k, pred=np.stack([fit(k, i) for i in (19061, 19062)]))
    report()
