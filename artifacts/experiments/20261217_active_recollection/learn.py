"""Can counterbalanced experience teach episodic reward use? Only a research diagnostic."""

from .core import np, torch, log, RUN, cat, load, save, time, sys, exists, write, se
from .episodes import Query, SEEDS, sweep, objective, test, inputs
from torch import nn
from copy import deepcopy


def pull():
    x = load("lesson")
    role = x["serial"]
    assert len(x["mode"]) == 896 * 4
    keep = x["keep"].reshape(-1)
    bank = cat([load(f"events_{i:04d}") for i in range(0, 896, 4)])
    valid = x["terminal"].cumsum(-1) - x["terminal"] == 0
    r = x["raw"] * valid
    allm = dict(
        y=(r * 0.997 ** np.arange(5)).sum(-1).mean(-1).reshape(-1, 2).astype("f"),
        r=r.mean(-2).reshape(-1, 2, 5).astype("f"),
        a=np.repeat(x["plans"].astype(int), 2, 0),
        t=np.tile([26, 62], len(role)),
        e=np.repeat(role, 2),
        b=np.repeat(np.arange(len(role)), 2),
        ok=keep,
        opposite=(np.arange(len(keep)) ^ 4),
        flip=(np.arange(len(keep)) ^ 2),
    )
    ev = dict(x=bank["x"], a=bank["a"], r=bank["r"], move=np.diff(bank["p"], axis=1).astype("i1"))
    return allm, ev


@torch.no_grad()
def precompute():
    allm, ev = pull()
    stim = cat([load(f"played{i:04d}") for i in range(0, 896, 4)])
    assert np.array_equal(allm["t"], stim["t"])
    d = {k: torch.as_tensor(v) for k, v in stim.items()}
    for s in SEEDS:
        name = f"teaching_{s}"
        if exists(name):
            continue
        net = sweep.rebuild("store:forecast_detach", s, "p", "cpu")
        states = []
        pred = []
        buffer = []
        hook = net.score.register_forward_pre_hook(lambda layer, x: buffer.append(x[0]))
        plans = torch.tensor(allm["a"])
        for i in torch.arange(len(plans)).split(128):
            z = net(d, i, plans[i])
            states.append(torch.stack(buffer, 2).half().numpy())
            buffer.clear()
            pred.append(z[1].numpy())
        hook.remove()
        save(name, x=np.concatenate(states), raw=np.concatenate(pred))
        log("visits", s, len(plans))


def learn(m, tab, bank, tr, val, s):
    torch.manual_seed(s + 471)
    order = torch.Generator().manual_seed(s + 32)
    opt = torch.optim.AdamW(m.parameters(), lr=0.002)
    hist = []
    top = 1.0e6
    for epoch in range(45):
        losses = []
        m.train()
        for i in tr[torch.randperm(len(tr), generator=order)].split(64):
            opt.zero_grad(set_to_none=True)
            loss = objective(tab, i, m(tab, bank, i))
            loss.backward()
            nn.utils.clip_grad_norm_(m.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            losses.append(float(loss.detach()))
        m.eval()
        with torch.no_grad():
            q = sum(float(objective(tab, g, m(tab, bank, g))) * len(g) for g in val.split(128)) / len(val)
        hist.append([epoch, float(np.mean(losses)), q])
        if q < top:
            top = q
            best = deepcopy(m.state_dict())
            at = epoch
        if epoch - at >= 7:
            break
    m.load_state_dict(best)
    return hist, at


@torch.no_grad()
def responses(m, tab, bank):
    trial = {"full": bank}
    other = tab["opposite"]
    k = tab["b"]
    opposite = k[other]
    rev = opposite[::2]
    assert len(rev) == len(bank["r"])
    assert torch.equal(rev, torch.arange(len(rev), device=rev.device) ^ 2)
    for name in ["switch", "first", "rest"]:
        z = {}
        for field, val in bank.items():
            take = val[rev].clone()
            if name == "first":
                take[:, 1:] = val[:, 1:]
            if name == "rest":
                take[:, 0] = val[:, 0]
            z[field] = take
        trial[name] = z
    out = {k: test(m, (tab, ev))[0].cpu().numpy() for k, ev in trial.items()}
    for k in ("no_reward", "empty", "eight"):
        out[k] = test(m, (tab, bank), k)[0].cpu().numpy()
    return out


def run(dev):
    tic = time.monotonic()
    tab, ev = pull()
    raw = {k: torch.as_tensor(v, device=dev) for k, v in tab.items()}
    bank = {k: torch.as_tensor(v, device=dev) for k, v in ev.items()}
    tr = torch.where(raw["ok"] & (raw["e"] < 512))[0]
    va = torch.where(raw["ok"] & (raw["e"] >= 512) & (raw["e"] < 640))[0]
    log("usable", len(tr), len(va))
    for s in SEEDS:
        orig = load(f"teaching_{s}")
        data = {**raw, **{k: torch.as_tensor(v, device=dev) for k, v in orig.items()}}
        for mode in ["self", "recent", "recall"]:
            name = f"adjusted_{mode}_{s}"
            if exists(name):
                continue
            torch.manual_seed(s + 65)
            m = Query(mode).to(dev)
            hist, at = learn(m, data, bank, tr, va, s)
            torch.save(
                dict(state={k: v.cpu() for k, v in m.state_dict().items()}, curve=hist, best=at),
                RUN / (name + ".pt"),
            )
            result = (
                responses(m, data, bank)
                if mode == "recall"
                else dict(full=test(m, (data, bank))[0].cpu().numpy())
            )
            save(name, **result)
            log(mode, s, hist[at], round(time.monotonic() - tic, 1))
        log("all", s, round(time.monotonic() - tic, 1))
    grade()


def summarize(x, table, step):
    ep = x["e"]
    truth = x["y"]
    take = x["ok"] & (x["t"] == step)
    flip = x["flip"]
    other = x["opposite"]
    index = np.arange(len(ep))
    fees = {k: truth[index, v.argmax(2)].mean(0) for k, v in table.items()}
    correct = truth.argmax(1)
    clear = (np.ptp(truth, axis=1) > 0.2) & take
    clear = (
        clear
        & clear[flip]
        & clear[other]
        & clear[flip[other]]
        & (correct != correct[flip])
        & (correct != correct[other])
        & (correct == correct[other[flip]])
    )
    result = {}
    for label, scores in table.items():
        c = scores.argmax(2)
        yes = c == correct
        both = (yes & yes[:, flip] & yes[:, other] & yes[:, other[flip]]).mean(0)
        result[label] = dict(
            pay=se(ep, fees[label], take, fees["self"]),
            gain=se(ep, fees[label], take, truth.mean(1)),
            predicted_switch=se(ep, (c != c[:, other]).mean(0), take),
            correct=se(ep, yes.mean(0), clear),
            allfour=se(ep, both, clear & (index < flip) & (index < other)),
            individual=[float(truth[index, sel][take].mean()) for sel in c],
        )
    return result


def grade():
    base, _ = pull()
    table = {}
    for mode in ("self", "recent", "recall"):
        data = [load(f"adjusted_{mode}_{s}") for s in SEEDS]
        table.update({(mode if k == "full" else k): np.stack([v[k] for v in data]) for k in data[0]})
    x = dict(**base)
    table["frozen"] = np.stack(
        [(load(f"teaching_{s}")["raw"] * 0.997 ** np.arange(5)).sum(-1) for s in SEEDS]
    )
    report = {}
    for role, mask in [("calibration", (x["e"] >= 512) & (x["e"] < 640)), ("transfer", x["e"] >= 640)]:
        a = {**x, "ok": x["ok"] & mask}
        report[role] = {k: summarize(a, table, k) for k in (26, 62)}
    for task, steps in [("hidden", [26, 62, 142]), ("simple", [22, 62, 142])]:
        data = load("hidden_games" if task == "hidden" else "games")
        idx = np.arange(len(data["ep"]) * 3)
        control = dict(
            e=data["ep"][idx // 3],
            t=np.array(steps)[idx % 3],
            flip=(idx // 3 ^ 1) * 3 + idx % 3,
            opposite=(idx // 3 ^ 2) * 3 + idx % 3,
            ok=data["equal"].reshape(-1),
            y=data["y"].reshape(-1, 2),
        )
        control["ok"] &= control["ok"][control["opposite"]]
        scores = {}
        for s in SEEDS:
            d, ev = inputs("p", task, "game", s, "cpu")
            for mode in ("self", "recent", "recall"):
                m = Query(mode)
                m.load_state_dict(
                    torch.load(RUN / f"adjusted_{mode}_{s}.pt", map_location="cpu", weights_only=True)[
                        "state"
                    ]
                )
                m.eval()
                scores.setdefault(mode, []).append(test(m, (d, ev))[0].numpy())
                if mode == "recall":
                    switched = {k: v[torch.arange(len(v)) ^ 2] for k, v in ev.items()}
                    scores.setdefault("switch", []).append(test(m, (d, switched))[0].numpy())
                    scores.setdefault("no_reward", []).append(test(m, (d, ev), "no_reward")[0].numpy())
            scores.setdefault("frozen", []).append(d["total"].numpy())
        scores = {k: np.stack(q) for k, q in scores.items()}
        save("extra_" + task, **scores)
        report[task] = {k: summarize(control, scores, k) for k in steps}
    write("variation", report)
    for r, v in report.items():
        log(
            r,
            [
                (
                    k,
                    round(p["recall"]["pay"]["mean"], 4),
                    round(p["recall"]["pay"]["reference"], 4),
                    p["recall"]["allfour"]["mean"] if p["recall"]["allfour"] else None,
                )
                for k, p in v.items()
            ],
        )


if __name__ == "__main__":
    if "--encode" in sys.argv:
        precompute()
    elif "--grade" in sys.argv:
        grade()
    else:
        run("cpu" if "--cpu" in sys.argv else "cuda")
