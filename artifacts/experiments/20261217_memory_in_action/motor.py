"""Unconstrained action imitation, with and without foresight. Only attended inputs are accessible."""

from .core import np, torch, OLD, restore, save, write, RUN, sys, time, log, guard
from .readers import Field, block
from .dataset import dataset
from .sweep import SEEDS
from copy import deepcopy
import torch.nn as nn
import torch.nn.functional as F

ARMS = (
    "sight",
    "store",
    "new",
    "old",
    "mean",
    "store:parallel",
    "sight:goal",
    "store:goal",
    "store:aux",
    "new:goal",
)


class Actor(nn.Module):
    def __init__(self, name):
        super().__init__()
        key, *mode = name.split(":")
        self.mode = mode[0] if mode else "serial"
        self.field = Field(key)
        self.time = nn.Embedding(8, 32)
        self.query = block(192 + 32, 128)
        self.ask = nn.Linear(128, 4 * (32 + 64))
        self.null = nn.Linear(128, 4)
        self.next = block(128 + 4 * 48, 128)
        self.second = nn.Linear(128, 4 * (32 + 64))
        self.readout = nn.Sequential(block(128 + 4 * 48 + 192, 192), nn.Dropout(0.12), nn.Linear(192, 17))
        self.goal = nn.Linear(128, len(self.field.coord))

    def forward(self, d, i, control="full", maps=False):
        f = self.field
        root, k, v, valid = f(d, i, control)
        z = root[:, None].expand(-1, 8, -1)
        x = self.query(torch.cat([z, self.time.weight[None].expand(len(i), -1, -1)], 2))

        def attend(q, layer, pos=None):
            key, r = layer(q).unflatten(2, (4, 96)).split([32, 64], -1)
            if pos is not None:
                r = f.turn(r, pos[:, :, None])
            scores = key.flatten(1, 2) @ k.transpose(1, 2) / (32**0.5) + (r.flatten(1, 2) @ f.phase.T) / (
                32**0.5
            )
            score = scores.masked_fill(~valid[:, None], -torch.inf)
            a = torch.cat((score, self.null(q).reshape(len(i), -1, 1)), 2).softmax(2)[:, :, :-1]
            return (a @ v).reshape(len(i), 8, -1), a.unflatten(1, (8, 4))

        p, w = attend(x, self.ask)
        h = self.next(torch.cat([x, p], -1))
        goal = self.goal(h)
        aim = None
        if self.mode == "goal":
            belief = goal.softmax(2) @ f.phase
            # Anticipate the prospective state, including where the very first choice could lead.
            aim = belief
        q, w1 = attend(x if self.mode == "parallel" else h, self.second, aim)
        logits = self.readout(torch.cat([h, q, z], 2))
        return logits, goal, (w, w1) if maps else None


def motor_targets(d, role):
    # Odometry labels are used only in the forecasting loss, never by Actor.forward.
    from importlib import import_module

    panels = import_module(OLD.__package__ + ".panels")
    episodes, L, src, _ = panels.labels(role == "dev")
    e = d["ep"].numpy()
    t = d["t"].numpy()
    n = np.array([ep.T for ep in episodes])
    p = L["s_pos"].astype(int)
    positions = src[e] + t
    np.testing.assert_array_equal(p[positions] - p[src[e]], d["pos"].numpy())
    horizon = np.minimum(t[:, None] + np.arange(1, 9), n[e, None])
    displacement = p[src[e, None] + horizon] - p[positions, None]
    xy = restore("camera")["delta"]
    lo = xy.min(0)
    index = np.full(tuple(xy.max(0) - lo + 1), -1, int)
    index[tuple((xy - lo).T)] = np.arange(len(xy))
    truth = index[tuple(np.moveaxis(displacement - lo, 2, 0))]
    assert (truth >= 0).all()
    return truth


def targets(role):
    if not (RUN / ("labels_" + role + ".npz")).exists():
        d = dataset(role, "actor")
        save("labels_" + role, goal=motor_targets(d, role))
    return restore("labels_" + role)["goal"]


def inputs(role, name, dev, n=None):
    d = dataset(role, "actor", n)
    keys = Actor(name).field.fields() + ["ep", "t", "act", "expert", "valid"]
    out = {k: d[k].to(dev) for k in keys}
    out["goal"] = torch.tensor(targets(role)[:n], device=dev)
    return out


def path(name, seed):
    return RUN / f"actor_{name}_{seed}.pt"


def rebuild(name, seed, dev):
    actor = Actor(name)
    actor.load_state_dict(torch.load(path(name, seed), map_location="cpu", weights_only=True)["state"])
    return actor.to(dev).eval().requires_grad_(False)


@torch.no_grad()
def prediction(net, d, control="full"):
    net.eval()
    a = []
    b = []
    for i in torch.arange(len(d["ep"]), device=d["ep"].device).split(256):
        x, g, _ = net(d, i, control)
        a.append(x.log_softmax(-1))
        b.append(g.argmax(-1))
    return torch.cat(a), torch.cat(b)


def fit(name, seed, dev, smoke=False):
    n = 512 if smoke else None
    tr = inputs("train", name, dev, n)
    va = inputs("valid", name, dev, n)
    gen = torch.Generator(device=dev).manual_seed(seed + 61)
    torch.manual_seed(seed)
    net = Actor(name).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=0.001, weight_decay=0.01)
    valid = va["expert"][:, 0]
    best = 1e6
    history = []
    tic = time.monotonic()
    for epoch in range(2 if smoke else 16):
        net.train()
        terms = []
        for i in torch.randperm(len(tr["ep"]), device=dev, generator=gen).split(256):
            opt.zero_grad(set_to_none=True)
            logits, goal, _ = net(tr, i)
            a = tr["act"][i].long()
            mask = tr["expert"][i]
            loss = F.cross_entropy(logits.flatten(0, 1), a.flatten(), reduction="none").reshape_as(mask)
            obj = (loss * mask).sum() / mask.sum().clamp_min(1)
            if net.mode in ("goal", "aux"):
                aux = F.cross_entropy(
                    goal.flatten(0, 1), tr["goal"][i].flatten(), reduction="none"
                ).reshape_as(mask)
                obj = obj + 0.25 * (aux * mask).sum() / mask.sum().clamp_min(1)
            obj.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            terms.append(obj.detach())
        x, _ = prediction(net, va)
        y = va["act"].long()
        nll = -x.gather(-1, y.unsqueeze(-1)).squeeze(2)
        err = float(nll[valid, 0].mean())
        accuracy = float((x[valid, 0].argmax(-1) == y[valid, 0]).float().mean())
        hist = [epoch + 1, float(torch.stack(terms).mean()), err, accuracy, float(nll[va["expert"]].mean())]
        history.append(hist)
        if err < best:
            best = err
            state = deepcopy(net.state_dict())
            at = epoch
        if not epoch:
            log("first", name, seed, hist, round(time.monotonic() - tic, 1))
        if epoch - at >= 4:
            break
    log("best", name, seed, history[at], round(time.monotonic() - tic, 1))
    if not smoke:
        dest = path(name, seed)
        tmp = dest.with_suffix(".partial")
        torch.save(dict(state={k: v.cpu() for k, v in state.items()}, history=history, best=at), tmp)
        tmp.replace(dest)


def lock(names):
    rows = {}
    for name in names:
        r = []
        for s in SEEDS:
            z = torch.load(path(name, s), map_location="cpu", weights_only=True)
            r.append(z["history"][z["best"]])
        rows[name] = np.array(r)
        log(name, np.mean(r, 0))

    def score(k):
        return rows[k][:, 2].mean()

    a = min([k for k in names if k.startswith("sight")], key=score)
    b = min([k for k in names if not k.startswith("sight")], key=score)
    write("motor_lock", dict(rows=rows, sight=a, memory=b))
    log("selected", a, b)


def grade(names, dev):
    for name in names:
        key = "motor_test_" + name
        if (RUN / (key + ".npz")).exists():
            continue
        d = inputs("dev", name, dev)
        out = {}
        for s in SEEDS:
            net = rebuild(name, s, dev)
            for control in (
                ["full"]
                if name.startswith("sight")
                else ["full", "empty", "wrong", "swap", "screen", "hidden", "blank"]
            ):
                logp, g = prediction(net, d, control)
                nll = -logp.gather(-1, d["act"].long().unsqueeze(2)).squeeze(2)
                out.setdefault("nll_" + control, []).append(nll.cpu().numpy())
                out.setdefault("pred_" + control, []).append(logp.argmax(-1).to(torch.int8).cpu().numpy())
                out.setdefault("p_" + control, []).append(logp[:, 0].exp().cpu().numpy())
                if control == "full":
                    out.setdefault("goal", []).append(g.cpu().numpy().astype("i2"))
        save(key, **{k: np.stack(v) for k, v in out.items()})
        del d
        log("evaluated", name)


def main():
    action = sys.argv[1]
    names = [s for s in sys.argv[2:] if not s.startswith("--")] or list(ARMS)
    dev = "cpu" if "--cpu" in sys.argv else "cuda"
    if action == "targets":
        for role in ("valid", "train", "dev"):
            log(role, targets(role).shape)
    if action == "fit":
        for s in SEEDS[:1] if "--smoke" in sys.argv else SEEDS:
            for k in names:
                if not path(k, s).exists():
                    guard()
                    fit(k, s, dev, "--smoke" in sys.argv)
    if action == "lock":
        lock(names)
    if action == "eval":
        grade(names, dev)


if __name__ == "__main__":
    main()
