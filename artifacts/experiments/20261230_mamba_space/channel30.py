"""A diagnostic using Saccade's own six recurrent mixers before any competing world objective.
No recurrent coefficients outside Mamba for the position correction in a neural arm."""

from base30 import C, D, B, F, M, GPU, TR, E, T, torch, np, sha, HERE, OLD, RUN, save, check
from torch import nn
import torch.nn.functional as fn
from functools import lru_cache
import time, sys, math, gc, json
import physical29 as J
import score29 as S

DEV = C.DEV
SEEDS = (1381, 2227)
SENSORS = ("good", "poor", "clean")
TYPES = ("pooled", "tag", "dated", "reference")
LAGS = (16, 64, 256, 768)


@lru_cache(maxsize=1)
def config():
    return D.read_ck()["cfg"]["belief"]


@lru_cache(maxsize=52)
def trajectory(g, mode):
    return C.load(g, mode, 28439)


def collect(group, steps=960):
    # Movement target is not present in the observation features supplied to an agent.
    obs = [trajectory(g, m) for g, j, m in group]
    x = {k: torch.stack([a[k][j, :steps] for a, (_, j, _) in zip(obs, group)]).to(DEV) for k in obs[0]}
    actual = torch.stack([trajectory(g, "clean")["pose"][j, :steps] for g, j, m in group]).to(DEV)
    return x, actual


def order(groups):
    spec = dict(shards=list(range(10, 20)), batch=6, conditions=list(SENSORS), order=61093, groups=groups)
    return [[(g, j, m) for g, j, m, seed in batch] for batch in T.ordering(spec)]


def relkeys(at, ordr, power):
    valid = at < ordr
    delta = B.clock(at - ordr) - B.clock(torch.zeros(1, device=at.device))
    return delta * F.spectrum(power) * valid[..., None]


def reference_keys():
    # One fixed norm per input slot. It does not depend on the evaluation set.
    power = torch.tensor(1.0)
    energy = []
    for m in SENSORS:
        x = trajectory(10, m)["selected"].long()
        energy.append(relkeys(x, torch.arange(x.shape[1])[None, :, None], power).square().sum(-1))
    avg = torch.cat(energy).mean((0, 1)).sqrt()
    orth = torch.linalg.qr(torch.randn(24, 2, generator=torch.Generator().manual_seed(926)))[0].T
    return orth * avg[:, None]


class Stack(nn.Module):
    def __init__(self):
        super().__init__()
        b = config()
        assert b["layers"] == 6 and b["width"] == 256 and b["d_state"] == 64
        self.m = nn.ModuleList([M.FunctionalMamba3(b) for i in range(b["layers"])])
        self.n = nn.ModuleList([nn.RMSNorm(256, eps=b["norm_eps"]) for i in range(b["layers"])])
        self.last = nn.RMSNorm(256, eps=b["norm_eps"])
        self.maxerr = None

    def forward(self, u, segment):
        # segment "truncated" keeps state but drops credit, "last" clears state per step.
        with torch.autocast(u.device.type, dtype=torch.bfloat16, enabled=GPU):
            x = u.bfloat16() if GPU else u
            for mix, norm in zip(self.m, self.n):
                y = norm(x)
                blank = mix.initial(len(x), x.device)
                call = lambda a, b: mix(a, b, backend="contiguous" if GPU else None)
                if segment == "last":
                    assert not torch.is_grad_enabled()
                    parts = []
                    for tokens in y.reshape(-1, 1, 256).split(512):
                        parts.append(call(tokens, mix.initial(len(tokens), x.device))[0])
                    z = torch.cat(parts).reshape_as(x)
                elif segment in ("truncated", "local64"):
                    parts = []
                    hold = blank
                    for seq in y.split(64, 1):
                        part, after = call(seq.contiguous(), hold)
                        parts.append(part)
                        hold = (
                            blank
                            if segment == "local64"
                            else M.Mamba3Carry(
                                *(v.detach() for v in (after.angle, after.ssm, after.k, after.v))
                            )
                        )
                    z = torch.cat(parts, 1)
                    if segment == "truncated":
                        # Use exactly the same forward as in the long-credit condition.
                        with torch.no_grad():
                            whole = call(y, blank)[0]
                        if self.maxerr is not None:
                            self.maxerr.append(
                                (z.detach().float() - whole.float()).norm() / whole.float().norm()
                            )
                        z = whole + (z - z.detach())
                elif segment == "full":
                    z = call(y, blank)[0]
                else:
                    raise ValueError(segment)
                x = x + z
            return self.last(x).float()


class Candidate(nn.Module):
    def __init__(self, kind, seed):
        super().__init__()
        assert kind in TYPES
        self.kind = kind
        torch.manual_seed(seed)
        self.head = F.Estimate("local" if kind == "reference" else "direct", 1.0)
        # The isolated listener is the only non-constant input.
        nn.init.kaiming_uniform_(self.head.listen.weight, a=math.sqrt(5))
        self.value = nn.Linear(64, 2, bias=False)
        self.inject = nn.Linear(48, 256, bias=False)
        self.register_buffer("const", reference_keys())
        if kind != "reference":
            torch.manual_seed(seed + 17079)
            self.stack = Stack()

    def signal(self, obs, encoded, intervention):
        look, body, valid, heard = encoded
        if self.kind in ("dated", "tag"):
            ctx = body[:, :, None].expand_as(look)
            val = self.value(torch.cat([ctx, look], -1)).tanh() * valid[..., None]
            if self.kind == "dated":
                old = obs["selected"].long()
                if intervention == "exchange":
                    old = old.roll(1, 0)
                stamps = torch.arange(old.shape[1], device=old.device)[None, :, None]
                keys = relkeys(old, stamps, self.head.power)
            else:
                keys = self.const
            source = (val.mT @ keys).flatten(-2)
            heard = heard + self.inject(source * math.sqrt(B.WIDTH))
        if intervention == "wrong":
            heard = heard.roll(1, 0)
        return heard

    def forward(self, obs, segment="full", operation="normal", provided=None):
        head = self.head
        inp = head.encode(obs, 0)
        shape = inp[1].shape
        if self.kind == "reference":
            # Same observations, no Mamba. Evaluate a long sequence by differentiating through exact blocked updates.
            y = B.initial(shape[0], DEV, 0)
            outputs = []
            for i in range(0, shape[1], 64):
                current = C.section(obs, i, i + 64)
                part = [v[:, i : i + 64] for v in inp]
                if operation == "wrong":
                    part[0] = part[0].roll(1, 0)
                u = head.predict(y, current, part, part[-1])
                outputs.append(u)
                y = B.Carry(u.h[:, -1:], u.path)
                if segment == "truncated":
                    y.h = y.h.detach()
                if segment == "last":
                    raise ValueError("use reference update intervention")
            return B.Update(
                torch.cat([outputs[0].h[:, :1]] + [x.h[:, 1:] for x in outputs], 1),
                y.path,
                0,
                None,
                None,
                torch.cat([x.risk for x in outputs], 1),
            )
        signal = provided if provided is not None else self.signal(obs, inp, operation)
        hidden = self.stack(signal, segment)
        return head.predict(B.initial(shape[0], DEV, 0), obs, inp, hidden)


def old_dates(n, length, seed, samples=32):
    gen = torch.Generator(device=DEV).manual_seed(seed)
    dates = torch.arange(length, device=DEV)
    return (
        torch.rand(n, length, samples, generator=gen, device=DEV)
        * (dates - 4).clamp_min(1)[None, :, None]
    ).long()


def error(u, obs, teacher, old, allow=None):
    n, t = old.shape[:2]
    row = torch.arange(n, device=old.device)[:, None, None]
    stamps = torch.arange(t, device=old.device)[None, :, None]
    key = B.clock(torch.arange(t, device=old.device))
    d = (key[old] - key[None, :, None]) @ u.prior().mT
    v = (u.path[:, (stamps[0, :, 0] - 1).clamp_min(0), None] - u.path[row, old]).clamp_min(0) + 0.0001
    p = obs["pose"]
    seen = p[row, old, :2] - p[:, :, None, :2]
    ideal = B.rot(
        teacher[row, old, :2] - teacher[:, :, None, :2], p[:, :, None, 2] - teacher[:, :, None, 2]
    )
    term = v.log() + 3 * torch.log1p((seen + d - ideal).square().sum(-1) / (4 * v))
    if allow is not None:
        return ((term * allow).sum(-1) / allow.sum(-1).clamp_min(1)).mean()
    return term[:, 5:].sum() / n / t / old.shape[-1]


def optim(agent, core_rate=0.0003):
    params = (
        list(agent.head.parameters()) + list(agent.inject.parameters()) + list(agent.value.parameters())
    )
    groups = [dict(params=params, lr=0.001, weight_decay=0.001)]
    if hasattr(agent, "stack"):
        groups.append(dict(params=agent.stack.parameters(), lr=core_rate, weight_decay=0.01))
    return torch.optim.AdamW(groups)


def one(agent, opt, steps, idx, segment):
    obs, target = collect(steps)
    prior = agent(obs, segment)
    q = old_dates(len(steps), 960, 93007 + idx)
    obj = error(prior, obs, target, q)
    (0.01 * obj).backward()
    norms = [
        torch.nn.utils.clip_grad_norm_(g["params"], 1.0, error_if_nonfinite=True)
        for g in opt.param_groups
    ]
    opt.step()
    opt.zero_grad(set_to_none=True)
    return torch.stack((obj.detach(), prior.risk.mean().detach(), *norms))


def sample(seed):
    # Representative learning data only, never used as a DEV endpoint.
    models = []
    for s in ("full", "truncated"):
        m = Candidate("dated", seed).to(DEV)
        opt = optim(m)
        tic = time.monotonic()
        m.stack.maxerr = []
        for j, examples in enumerate(order(4)):
            check()
            obj = one(m, opt, examples, j, s)
            print("test", s, j, obj.tolist(), round(time.monotonic() - tic, 3), flush=True)
        models.append(max([float(x) for x in m.stack.maxerr], default=0))
        del m, opt
    return models


def test():
    assert GPU
    TR.pin_kernels()
    x = Candidate("dated", 1381).to(DEV)
    torch.nn.init.normal_(x.head.express.weight, std=0.012)
    rows = order(1)[0][:2]
    obs, c = collect(rows, 192)
    y = x.signal(obs, x.head.encode(obs, 0), "normal").detach().requires_grad_()
    outputs = []
    for mode in ("full", "truncated"):
        h = x(obs, mode, provided=y)
        a = h.prior()[:, -1].sum()
        early = torch.autograd.grad(a, y, retain_graph=True)[0]
        norms = [float(p.norm()) for p in early.split(64, 1)]
        assert norms[2] > 0 and (
            (norms[0] > 0 and norms[1] > 0) if mode == "full" else norms[:2] == [0.0, 0.0]
        ), norms
        dense = B.movement(h, obs["pose"], c)[0]
        dates = torch.arange(192, device=DEV)
        z = dates[None, None].expand(2, 192, 192)
        masked = error(h, obs, c, z, z <= dates[None, :, None] - 5)
        gap = float((masked - dense).abs().detach())
        assert gap < 1.0e-5
        # Test change in subsequent inputs against the full network.
        later = y.detach().clone()
        later[:, 70:] *= -1.0
        with torch.no_grad():
            altered = x(obs, mode, provided=later)
            post = float((altered.h[:, 71:] - h.h[:, 71:]).abs().max())
            prior = float((altered.h[:, :71] - h.h[:, :71]).abs().max())
            assert post > 0 and prior == 0, (post, prior)
        outputs.append((h.h.detach(), h.risk.detach(), norms, gap, prior, post))
    assert torch.equal(outputs[0][0], outputs[1][0]) and torch.equal(outputs[0][1], outputs[1][1])
    print([(w[2], w[3:]) for w in outputs], flush=True)
    errors = sample(1381)
    assert max(errors) < 0.01, errors
    save(
        "channel_check",
        dict(
            derivatives=[w[2:] for w in outputs], forward=True, short_replay=errors, source=sha(__file__)
        ),
    )


def stamp():
    return dict(
        code=sha(__file__),
        sensor=C.config_tables()["sources"],
        brain=sha(D.W / "package.json"),
        basis=sha(OLD / "frame29.py"),
        objective=sha(OLD / "belief29.py"),
    )


def label(kind, segment, seed):
    return f"{kind}_{segment}_{seed}"


def model_path(kind, segment, seed):
    return RUN / f"scan_{label(kind, segment, seed)}.pt"


def learn(kind, segment, seed):
    book = json.loads((HERE / "channel.json").read_text())
    assert book["source"] == stamp()
    assert json.loads((HERE / "channel_check.json").read_text())["source"] == sha(__file__)
    key = label(kind, segment, seed)
    assert key in book["arms"]
    n = book["groups"]
    case = order(n)
    model = Candidate(kind, seed).to(DEV)
    opt = optim(model, book["lr"])
    out = model_path(kind, segment, seed)
    logs = []
    if out.exists():
        rec = torch.load(out, weights_only=True, map_location="cpu")
        assert rec["book"] == book and rec["key"] == key
        model.load_state_dict(rec["weights"])
        opt.load_state_dict(rec["opt"])
        logs = rec["rows"]
    count = sum(v.numel() for v in model.parameters())
    tic = time.monotonic()
    for idx in range(len(logs), n):
        check()
        metrics = one(model, opt, case[idx], idx, segment).detach().cpu().tolist()
        assert np.isfinite(metrics).all()
        logs.append(metrics)
        if (idx + 1) % 40 == 0 or idx + 1 == n:
            print(
                key,
                idx + 1,
                np.mean(logs[-40:], 0).round(6),
                round(time.monotonic() - tic, 2),
                flush=True,
            )
        if (idx + 1) % 120 == 0 or idx + 1 == n:
            temp = out.with_suffix(".part")
            torch.save(
                dict(book=book, key=key, weights=model.state_dict(), opt=opt.state_dict(), rows=logs),
                temp,
            )
            temp.replace(out)
    save(
        "scan_train_" + key,
        dict(
            key=key,
            count=count,
            groups=len(logs),
            receipt=sha(out),
            source=sha(__file__),
            epoch=[np.mean(logs[i : i + 120], 0) for i in range(0, n, 120)],
        ),
    )
    return model.eval()


@torch.no_grad()
def testmodel(model, name):
    from validate_score import Reading
    from factor29 import average_ci
    from score29 import result

    options = (
        ("full", "last", "local64", "wrong", "exchange")
        if model.kind == "dated"
        else ("full", "last", "local64", "wrong")
    )
    if model.kind == "reference":
        options = ("full", "wrong")
    values = {}
    tic = time.monotonic()
    for m in SENSORS:
        parts = []
        errors = []
        for g in (2, 3, 4, 5):
            for j in range(0, 24, 6):
                check()
                records = [(g, k, m) for k in range(j, j + 6)]
                x, ref = collect(records, 1001)
                raw = x["pose"].cpu().numpy()
                outputs = {}
                for k in options:
                    seg = k if k in ("full", "last", "local64") else "full"
                    answer = model(x, seg, k)
                    outputs[k] = answer.prior(), answer.path
                panel = E.gauges((None, x, ref), dict(prefix=outputs["full"][1]), outputs)
                arr = {k: h.cpu().numpy().copy() for k, (h, _) in outputs.items()}
                for i in range(6):
                    table = Reading(pose=raw[i], **{"field_" + k: v[i] for k, v in arr.items()})
                    row = {k + ":hit": v for k, v in J.address(g, j + i, table).items()}
                    for k, v in zip(["raw", *outputs], panel[i].cpu().numpy()):
                        for offset, ix in ((16, 1), (64, 3), (256, 5), (768, 7)):
                            row[k + ":err" + str(offset)] = np.array([1.0, v[ix, 0]])
                        row[k + ":coverage"] = np.array([1.0, v[5, 2]])
                    rel = J.relation(g, j + i, table, x["selected"][i].cpu().numpy().astype(int))
                    for tier in ("all", "distinct", "isolated"):
                        for k, y in rel[tier].items():
                            row[tier + ":" + k] = y
                    parts.append(row)
                errors.append(np.array([np.mean(abs(v)) for v in arr.values()]))
        tables = {k: np.stack([r[k] for r in parts]) for k in parts[0]}
        assert len(parts) == 96 and tables["file:hit"][:, 0].sum() == 9944
        saved = RUN / f"scan_{name}_{m}.npz"
        np.savez(saved, **tables)
        report = values[m] = dict(source=sha(saved), norm=np.mean(errors, 0))
        for task in ("err16", "err64", "err256", "err768", "hit", "coverage"):
            who = report[task] = {}
            success = tables["full:" + task]
            key = "file" if task == "hit" else "raw"
            for cond in [key, *options[1:]]:
                if cond == "raw" and task == "coverage":
                    who["average"] = average_ci(success)
                else:
                    who[cond] = result(success, tables[cond + ":" + task])
        report["hidden"] = {
            k: result(tables[k], tables[k.replace("later", "gone")])
            for k in tables
            if k.endswith(("full_later", "full_ray_later"))
        }
        print(
            name,
            m,
            "lag256",
            round(report["err256"]["raw"]["left"], 4),
            "hit",
            round(report["hit"]["file"]["left"], 5),
            round(time.monotonic() - tic, 1),
            flush=True,
        )
    save("scan_scores_" + name, values)


if __name__ == "__main__":
    assert GPU
    TR.pin_kernels()
    if sys.argv[1] == "test":
        test()
    else:
        import stable

        torch.use_deterministic_algorithms(True)
        for key in sys.argv[1:]:
            kind, segment, seed = key.split("_")
            with stable.use():
                model = learn(kind, segment, int(seed))
            testmodel(model, key)
            del model
            gc.collect()
