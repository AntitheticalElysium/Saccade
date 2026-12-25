"""Counterfactual-free supplementary test. Learn from single transitions, compose a distribution over contact states."""

from .lab import np, torch, save, write, OUT, PAST, data, measure, make
from .panels import CTRL
from .decide import mlp, SEEDS, files
from torch import nn
from copy import deepcopy
import sys
from importlib import import_module


def pull(role, keys):
    out = []
    for path in files(role):
        with np.load(path) as z:
            out.append({k: torch.from_numpy(z[k]) for k in keys})
    return {k: torch.cat([r[k] for r in out]) for k in keys}


class Immediate(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(mlp(256 + 8, 96), nn.Dropout(0.12))
        self.item = mlp(17, 64)
        self.out = nn.Sequential(mlp(160, 128), nn.Dropout(0.12), nn.Linear(128, 1))

    def forward(self, body, present, x):
        t = self.body(body)
        q = self.item(torch.cat([x * present[..., None], present[..., None].float()], -1))
        if q.ndim == 3:
            t = t[:, None].expand(-1, q.shape[1], -1)
        return self.out(torch.cat([t, q], -1)).squeeze(-1)


def mapper():
    return nn.Sequential(nn.LayerNorm(64), mlp(64, 128), mlp(128, 96), nn.Linear(96, 16))


def samples(role):
    x = pull(role, ["current", "p", "local_b", "local_p", "local_r", "local_v"])
    ctx = torch.cat([x["local_b"], x["local_v"]], 1).float()
    # Train the decoder on current readable pairs only. Camera mask from the learned calibration.
    cells = torch.load(OUT / "projection.pt", map_location="cpu", weights_only=True)["cells"]
    j = torch.randint(len(cells), (len(x["p"]), 12), generator=torch.Generator().manual_seed(773))
    ix = cells[j]
    now = torch.arange(len(ix))[:, None]
    return (
        (ctx, x["local_p"].float(), x["local_r"].float()),
        (x["current"][now, ix].flatten(0, 1).float(), x["p"][now, ix].flatten(0, 1).float()),
    )


def fit(tr, va, seed, local):
    torch.manual_seed(seed)
    model = Immediate() if local else mapper()
    opt = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.001)
    best = 1e8
    history = []

    def cost(x, y, i):
        if local:
            valid = (torch.rand(len(i)) > 0.2) if model.training else torch.ones(len(i), dtype=torch.bool)
            pred = model(x[0][i], valid, x[1][i])
        else:
            pred = model(x[0][i])
        return (pred - y[i]).square().mean()

    for epoch in range(22):
        model.train()
        for i in torch.randperm(len(tr[0])).split(512 if local else 2048):
            opt.zero_grad(set_to_none=True)
            cost(tr[:-1], tr[-1], i).backward()
            opt.step()
        with torch.no_grad():
            model.eval()
            mse = sum(
                float(cost(va[:-1], va[-1], i)) * len(i) for i in torch.arange(len(va[0])).split(2048)
            ) / len(va[0])
            history.append(mse)
            if mse < best:
                best = mse
                at = epoch
                params = deepcopy(model.state_dict())
        if epoch - at >= 4:
            break
    print(seed, local, len(tr[0]), at + 1, best, flush=True)
    return params, history


@torch.no_grad()
def geometry():
    model, _, _ = make("cpu")
    loc = model.denoiser.place.location
    cal = data("geometry")
    emp = torch.tensor(cal["emp"])
    address = torch.tensor(cal["address"])
    seq = torch.tensor(CTRL[:, :4])
    delta = emp[seq]
    patterns = torch.tensor(np.indices([2] * 4).reshape(4, -1).T.copy()).long()
    trace = (delta[:, None] * patterns[None, :, :, None]).cumsum(2)
    pos = torch.cat([torch.zeros_like(trace[:, :, :1]), trace], 2)
    index = address[seq[:, [0, 1, 2, 3, 3]]]
    qs = loc.phase(pos) + loc.psi[index[:, None]]
    qc = torch.cat([qs.cos(), qs.sin()], -1)
    cells = loc.world.nonzero()[:, 0]
    out = dict(cells=cells, patterns=patterns)
    for key, offset in [("real", delta.sum(1) * 0), ("future", delta.sum(1))]:
        basis = loc.sightings(loc.phase(offset))
        score = torch.einsum("amjd,aid->amji", qc, basis) / loc.W.shape[0]
        val, ix = score.max(-1)
        out[key] = cells[ix]
        out[key + "_mask"] = val.double() > model.denoiser.place.null
    torch.save(out, OUT / "projection.pt")


def train():
    geometry()
    tr = samples("train")
    v = samples("valid")
    for seed in SEEDS:
        path = OUT / f"passive{seed}.pt"
        if path.exists():
            continue
        weights = [fit(tr[i], v[i], seed, i == 0) for i in range(2)]
        torch.save(weights, path)


@torch.no_grad()
def predict(role):
    a = pull(role, ["index", "b", "p", "v"])
    snap = torch.load(OUT / "projection.pt", map_location="cpu", weights_only=True)
    m = snap["patterns"].bool()
    sym = snap["real_mask"]
    planned = snap["future_mask"]
    ix = snap["real"]
    ii = snap["future"]
    plan = torch.arange(8)[:, None, None]

    def load_move():
        net = import_module("artifacts.experiments.20261216_aw1_readouts.access").Access("sensor")
        ref = torch.load(PAST / "effect16201.pt", map_location="cpu", weights_only=True)
        net.load_state_dict(ref["weights"]["sensor"]["params"])
        return net.eval()

    move = load_move()
    worlds = []
    for seed in SEEDS:
        weights = torch.load(OUT / f"passive{seed}.pt", map_location="cpu", weights_only=True)
        body = Immediate()
        reg = mapper()
        body.load_state_dict(weights[0][0])
        reg.load_state_dict(weights[1][0])
        worlds.append((body.eval(), reg.eval()))
    order = a["index"].argsort()
    np.testing.assert_array_equal(a["index"][order], np.arange(len(data(role + "_panel")["rows"])))
    result = {}
    at = 0
    for f in files(role):
        with np.load(f) as raw:
            bank = torch.from_numpy(raw["field"]).float()
        n = len(bank)
        sel = torch.arange(at, at + n)
        at += n
        current = a["p"][sel].float()
        context = torch.cat([a["b"][sel], a["v"][sel]], 1).float()
        response = []
        for body, reg in worlds:
            memory = reg(bank[..., :64])
            stored = bank[..., 64] > 0
            for mode in ("visible", "true", "shift", "valueonly"):
                bank_ix = plan ^ 1 if mode == "shift" else plan
                available = planned & stored[:, bank_ix, ii]
                if mode == "visible":
                    available = available & False
                if mode == "valueonly":
                    available = available.clone()
                    available[..., :4] = False
                patch = torch.where(sym[None, ..., None], current[:, ix], memory[:, bank_ix, ii])
                present = sym | available
                pv = move(patch[..., :4, :].reshape(-1, 16), None).sigmoid().reshape(n, 8, 16, 4)
                prob = torch.where(present[..., :4], pv, torch.full_like(pv, 0.5))
                joint = torch.where(m[None, None], prob, 1 - prob).prod(-1)
                torch.testing.assert_close(joint.sum(-1), torch.ones((n, 8)), atol=1e-5, rtol=0)
                pred = body(context, present[..., -1].flatten(1), patch[..., -1, :].flatten(1, 2)).reshape(
                    n, 8, 16
                )
                response.append((mode, (pred * joint).sum(-1)))
        for mode in ("visible", "true", "shift", "valueonly"):
            result.setdefault(mode, []).append(torch.stack([x for k, x in response if k == mode]))
    save("passive_" + role, **{k: torch.cat(v, 1)[:, order].numpy() for k, v in result.items()})


def report(role):
    from .judge import utility, metric

    z = data("passive_" + role)
    u = utility(role)
    ep, _, kind = u["rows"].T
    out = {}
    for name, sel, mask in [
        ("ordinary", kind == 0, None),
        ("enriched", kind == 1, None),
        ("clear", kind == 1, u["clear"]),
    ]:
        scores = {k: metric(v, u, mask) for k, v in z.items()}
        out[name] = {
            k: {m: measure(ep, s.mean(0), sel, scores["visible"][m].mean(0)) for m, s in x.items()}
            for k, x in scores.items()
        }
        print(role, name, out[name]["true"]["total"], flush=True)
    write("passive_" + role, out)


if __name__ == "__main__":
    if "--report" not in sys.argv:
        train()
    for role in ("valid",) if "--valid" in sys.argv else ("valid", "dev"):
        if "--report" not in sys.argv:
            predict(role)
        report(role)
