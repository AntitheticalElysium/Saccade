"""A demand-driven read of completed experiences. No simulator state or semantic labels in the read."""

from .core import torch, np, RUN, log, time, mod, save, write, LAST, sys, load, exists, se, guard
from .associate import dataset
from . import scenario
from torch import nn
from copy import deepcopy

sweep = mod(LAST + "sweep")
natural = mod(LAST + "natural")
SEEDS = sweep.SEEDS
MODES = ["self", "recent", "recall"]


def split(task, tag, role):
    if role in ["simple", "hidden"]:
        prefix = "" if role == "simple" else "hidden_"
        scenario.CUTS = (26 if prefix else 22, 62, 142)
        d, x = scenario.read(prefix)
        e = x["ep"]
        t = d["t"].numpy()
        v = dict(
            index=torch.arange(len(e)),
            plans=torch.tensor(x["action"]),
            rows=torch.tensor(np.c_[e, t]),
            total=torch.tensor(x["y"]),
        )
        return d, v
    if tag == "real":
        d, v = natural.windows(role)
        v["rows"] = torch.stack([d[k][v["index"]] for k in ["ep", "t"]], 1)
        return d, v
    d = dataset.dataset(role)
    v = dataset.branch(role, tag)
    if role != "train":
        active = v["rows"][:, 2] == 0
        v = {k: t[active] for k, t in v.items()}
    return d, v


def label(task, role, tag, seed):
    return f"repr_{task}_{role}_{tag}_{seed}"


@torch.no_grad()
def compute(task, role, tag, s, d, v, dev):
    key = label(task, role, tag, s)
    if exists(key):
        return
    m = sweep.rebuild("store:forecast_detach", s, task, dev)
    hidden = []
    hook = m.score.register_forward_pre_hook(lambda net, x: hidden.append(x[0].detach()))
    states = []
    reward = []
    raw = []
    for j in torch.arange(len(v["index"])).split(144):
        g = v["index"][j]
        inp = {k: d[k][g].to(dev) for k in m.field.fields() + ["t"]}
        r = m(inp, torch.arange(len(j), device=dev), v["plans"][j].to(dev))
        states.append(torch.stack(hidden, 2).half().cpu().numpy())
        hidden.clear()
        reward.append(r[1].cpu().numpy())
        raw.append(r[0].cpu().numpy())
    hook.remove()
    total = np.concatenate(raw)
    if role == "dev" and tag in ("p", "q"):
        name = "store:forecast_detach"
        old = mod(LAST + "core")
        scores = (
            old.restore(f"pred_p_{tag}_{name}")["full"] if task == "p" else old.restore("nat_" + tag)[name]
        )
        np.testing.assert_allclose(scores[SEEDS.index(s)], total, rtol=0.001, atol=0.001)
    if role in ("simple", "hidden"):
        old = load(("hidden_" if role == "hidden" else "") + "route_votes")
        np.testing.assert_allclose(old[task + "_store_full"][SEEDS.index(s)], total, rtol=0.001, atol=0.001)
    save(key, x=np.concatenate(states), raw=np.concatenate(reward), total=total)
    log("extracted", task, role, tag, s, total.shape)


def extract(task, dev, roles=None):
    for role in roles or ("valid", "train", "dev", "simple", "hidden"):
        for tag in (
            ("q", "autoregressive", "7", "p")
            if role == "dev"
            else ["game"]
            if role in ("simple", "hidden")
            else ["real" if task == "natural" else "p"]
        ):
            dest = f"offers_{task}_{role}_{tag}"
            if exists(dest) and all(exists(label(task, role, tag, s)) for s in SEEDS):
                continue
            guard()
            d, z = split(task, tag, role)
            e, t = z["rows"].numpy()[:, :2].T
            if role == "train":
                assert len(np.unique(e)) == 1400
            save(
                dest,
                e=e,
                t=t,
                a=z["plans"].numpy(),
                y=z["total"].numpy().astype("f"),
                r=z["r"].numpy().astype("f") if "r" in z else np.zeros((len(e), 1)),
            )
            for s in SEEDS:
                compute(task, role, tag, s, d, z, dev)
            del z, d


class Query(nn.Module):
    def __init__(self, mode):
        super().__init__()
        self.mode = mode
        self.a = nn.Embedding(17, 16)
        self.state = nn.Sequential(nn.LayerNorm(256), nn.Linear(256, 80), nn.SiLU())
        self.ask = nn.Linear(96, 4 * 24)
        self.encode = nn.Sequential(nn.LayerNorm(512), nn.Linear(512, 64), nn.SiLU())
        self.kv = nn.Linear(84, 4 * (24 + 16))
        self.null = nn.Linear(96, 4)
        self.step = nn.Sequential(
            nn.Linear(96 + 4 * 16 + 1, 80), nn.SiLU(), nn.Dropout(0.1), nn.Linear(80, 1)
        )
        nn.init.zeros_(self.step[-1].weight)
        nn.init.zeros_(self.step[-1].bias)

    def forward(self, d, events, g, control="full", trace=False):
        x = d["x"][g]
        raw = d["raw"][g]
        n, p, horizon, _ = x.shape
        q = torch.cat((self.state(x.float()), self.a(d["a"][g])), 3).flatten(1, 2)
        b = d["b"][g]
        t = d["t"][g]
        # Select *completed* real transitions only. All transforms are positionwise.
        z = events["x"][b]
        if control == "other":
            b = d["b"][g.roll(1)]
            z = events["x"][b]
        r = events["r"][b].float()
        if control == "no_reward":
            r = r * 0
        dt = t[:, None] - torch.arange(z.size(1), device=z.device)[None]
        ok = dt > 0
        if self.mode == "self" or control == "empty":
            ok = ok & False
        if self.mode == "recent" or control == "eight":
            ok = ok & (dt <= 8)
        if control == "older":
            ok = ok & (dt > 8)
        if control == "reorder":
            # Reverse the association to reward within the causal prefix, not the whole padded episode.
            r = torch.gather(r, 1, (dt - 1).clamp(min=0))
        f = torch.cat(
            [
                self.encode(z.float()),
                self.a(events["a"][b].long()),
                r[:, :, None],
                events["move"][b].float(),
                torch.log1p(dt.clamp_min(0).float())[:, :, None] / 5,
            ],
            2,
        )
        k, v = self.kv(f).unflatten(-1, (4, 40)).transpose(1, 2).split((24, 16), 3)
        query = self.ask(q).unflatten(-1, (4, 24)).transpose(1, 2)
        s = query @ k.transpose(-1, -2) / (24**0.5)
        s = s.masked_fill(~ok[:, None, None], -torch.inf)
        a = torch.cat((s, self.null(q).transpose(1, 2).unsqueeze(3)), 3).softmax(3)[:, :, :, :-1]
        u = (a @ v).transpose(1, 2).flatten(2)
        dx = self.step(torch.cat([q, u, raw.flatten(1)[..., None]], 2)).reshape_as(raw)
        y = raw + dx
        value = (y * 0.997 ** torch.arange(horizon, device=y.device)).sum(-1)
        if trace:
            return value, y, a.reshape(n, 4, p, horizon, -1)
        return value, y


def inputs(task, role, tag, s, dev):
    table = load(f"offers_{task}_{role}_{tag}")
    a = load(label(task, role, tag, s))
    d = {**table, **a}
    ev = load("event_" + role)
    if role in ("simple", "hidden"):
        idx = np.arange(len(table["e"])) // 3
    else:
        idx = np.searchsorted(ev["ep"], table["e"])
        np.testing.assert_array_equal(ev["ep"][idx], table["e"])
    assert (table["t"] <= ev["a"].shape[1]).all()
    d["b"] = idx
    events = dict(a=ev["a"], x=ev["x"], r=ev["r"], move=np.diff(ev["p"], axis=1).astype("i1"))

    def convert(a):
        return {k: torch.as_tensor(x, device=dev) for k, x in a.items()}

    return convert(d), convert(events)


def mean0(x):
    return x - x.mean(-1, keepdim=True)


def objective(d, g, o):
    err = o[0] - d["y"][g]
    return mean0(err).square().mean() + 0.25 * err.square().mean() + 0.5 * (o[1] - d["r"][g]).square().mean()


@torch.no_grad()
def test(net, pair, control="full"):
    d, bank = pair
    net.eval()
    out = []
    for g in torch.arange(len(d["t"]), device=d["t"].device).split(96):
        v = net(d, bank, g, control)
        out.append(v)
    return tuple(torch.cat(vals) for vals in zip(*out))


def dest(task, name, s):
    return RUN / f"event-{task}-{name}-{s}.pt"


def fit(task, mode, s, tr, va, dev):
    if dest(task, mode, s).exists():
        return
    tic = time.monotonic()
    torch.manual_seed(s + 414)
    net = Query(mode).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=0.001, weight_decay=0.01)
    d, bank = tr
    val = va[0]
    ix = torch.arange(len(val["t"]), device=dev)
    best = 1.0e6
    trace = []
    for epoch in range(12):
        errs = []
        net.train()
        for g in torch.randperm(len(d["t"]), device=dev).split(96):
            opt.zero_grad(set_to_none=True)
            out = net(d, bank, g)
            obj = objective(d, g, out)
            obj.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            errs.append(obj.detach())
        err = float(objective(val, ix, test(net, va)))
        trace.append([epoch + 1, float(torch.stack(errs).mean()), err])
        if err < best:
            weights = deepcopy(net.state_dict())
            best = err
            at = epoch
        if epoch - at >= 3:
            break
    torch.save(
        dict(state={k: v.cpu() for k, v in weights.items()}, best=at, trace=trace), dest(task, mode, s)
    )
    log(task, mode, s, trace[at], round(time.monotonic() - tic, 1))


def evaluate(task, role, tag, dev):
    data = {}
    for s in SEEDS:
        pair = inputs(task, role, tag, s, dev)
        d = pair[0]
        for mode in MODES:
            net = Query(mode).to(dev)
            net.load_state_dict(
                torch.load(dest(task, mode, s), map_location="cpu", weights_only=True)["state"]
            )
            for cond in (
                ["full", "empty", "eight", "older", "no_reward", "reorder"] if mode == "recall" else ["full"]
            ):
                key = mode if cond == "full" else cond
                data.setdefault(key, []).append(test(net, pair, cond)[0].cpu().numpy())
            if mode == "recall" and s == SEEDS[0]:
                # Scramble every ineligible event. No forecast is allowed to see it.
                g = torch.arange(32, device=dev)
                y = net(*pair, g)[0]
                edited = {}
                for k, v in pair[1].items():
                    u = v[d["b"][g]].clone()
                    valid = torch.arange(u.size(1), device=dev)[None] >= d["t"][g, None]
                    u[valid] = 0
                    edited[k] = u
                pivot = d.copy()
                pivot["b"] = g
                torch.testing.assert_close(net(pivot, edited, g)[0], y, rtol=0, atol=0)
        data.setdefault("frozen", []).append(d["total"].cpu().numpy())
        ep = d["e"].cpu().numpy()
        y = d["y"].cpu().numpy()
        del d, pair
    values = {k: np.stack(w) for k, w in data.items()}
    save(f"event_scores_{task}_{role}_{tag}", e=ep, y=y, **values)
    mask = {"all": ep >= 0}
    if role in ("simple", "hidden"):
        q = load("games" if role == "simple" else "hidden_games")
        mask = {
            str(t): q["equal"].reshape(-1) & (np.arange(len(ep)) % 3 == j)
            for j, t in enumerate([22 if role == "simple" else 26, 62, 142])
        }
    chosen = {k: y[np.arange(len(ep)), w.argmax(2)].mean(0) for k, w in values.items()}
    out = {n: {k: se(ep, chosen["recall"], used, v) for k, v in chosen.items()} for n, used in mask.items()}
    write(f"episodes_{task}_{role}_{tag}", out)
    log(
        task,
        role,
        tag,
        [(n, round(q["self"]["mean"], 5), round(q["self"]["difference"], 5)) for n, q in out.items()],
    )


def run(task, dev):
    train = "p" if task == "p" else "real"
    for s in SEEDS:
        tr = inputs(task, "train", train, s, dev)
        va = inputs(task, "valid", train, s, dev)
        for key in MODES:
            fit(task, key, s, tr, va, dev)
        del tr, va
    for role, tag in [
        ("dev", "q"),
        ("dev", "autoregressive"),
        ("dev", "p"),
        ("dev", "7"),
        ("simple", "game"),
        ("hidden", "game"),
    ]:
        evaluate(task, role, tag, dev)


if __name__ == "__main__":
    task = sys.argv[2]
    dev = "cpu" if "--cpu" in sys.argv else "cuda"
    if dev == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.32)
    if sys.argv[1] == "extract":
        extract(task, dev, [q for q in sys.argv[3:] if not q.startswith("--")] or None)
    else:
        run(task, dev)
