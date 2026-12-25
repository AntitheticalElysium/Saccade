"""Does the frozen shared sensory match transfer after teaching its utility on arbitrary commands?"""

from .core import torch, np, world, load, save, write, D, guard, RUN, log, time, se, exists, SEEDS, sys
from . import relate, episodes, match
from torch.nn import functional as F
from copy import deepcopy


MODE = next((v for v in ("ordinary", "exposed") if "--" + v in sys.argv), "")
STEM = "utility" + ("_" + MODE if MODE else "")


def fixed(s):
    net = match.Match()
    net.load_state_dict(
        torch.load(
            RUN / (f"tuned_{MODE}_{s}.pt" if MODE else f"matching_{s}_learned.pt"),
            map_location="cpu",
            weights_only=True,
        )["state"]
    )
    return net.eval()


@torch.no_grad()
def inputs(role, test):
    tic = time.monotonic()
    tag = "q" if role == "dev" else "p"
    d, z = episodes.split("p", tag, role)
    events = load("event_" + role)
    ep = events["ep"]
    panel = load(f"offers_p_{role}_{tag}")
    rows = np.searchsorted(ep, panel["e"])
    np.testing.assert_array_equal(panel["e"], ep[rows])
    idx = z["index"]
    for k in ["t", "ep"]:
        np.testing.assert_array_equal(d[k][idx].numpy(), panel[k[0]])
    plans = z["plans"]
    assert (panel["t"] <= 256).all()

    def materialize():
        if role == "dev":
            return torch.tensor(load("ordinary_inputs")["states"])
        if exists("utility_p_" + role):
            return torch.tensor(load("utility_p_" + role)["p"])
        p, cfg, split = world("cpu")
        eps = split["train"]
        cache = torch.zeros(len(ep), 256, 81, 16, dtype=torch.float16)
        for j, i in enumerate(ep):
            q = eps[i]
            t = min(q.T, 256)
            cache[j, :t] = p.perception.periphery(torch.tensor(D.frames_of(q, 0, t - 1)))[0].half()
            np.testing.assert_array_equal(
                D.episode_fields(q)["actions_taken"].numpy()[:t], events["a"][j, :t]
            )
        save("utility_p_" + role, p=cache.numpy())
        return cache

    p = materialize()
    log(role, "source", len(ep), round(time.monotonic() - tic, 1))
    for s, seed in zip(SEEDS, episodes.SEEDS):
        key = f"{STEM}_{role}_{s}"
        if exists(key) and not test:
            continue
        guard()
        code = relate.binding(s, False)
        net = fixed(s)
        base = episodes.sweep.rebuild("store:forecast_detach", seed, "p", "cpu")
        seq = torch.zeros((len(idx), 81, 64))
        active = np.unique(rows[:128]) if test else np.arange(len(ep))
        for j in torch.tensor(active).split(8):
            unique = j.numpy()
            k = np.flatnonzero(np.isin(rows, unique))
            g = np.searchsorted(unique, rows[k])
            length = panel["t"][k]
            a = torch.tensor(events["a"][unique].astype(int))
            r = torch.tensor(events["r"][unique]).float()
            w = net.event(torch.cat([net.cmd(a), r[..., None]], 2)).exp()
            f = F.normalize(code.q(p[j].float()), dim=-1)
            v = torch.cumsum(f * w[:, :, :, None], dim=1)
            y = net.null.exp() + w.cumsum(1)
            seq[k] = torch.where(
                torch.tensor(length > 0)[:, None, None], v[g, length - 1] / y[g, length - 1, :, None], 0.0
            )
        out = {}
        for i in torch.arange(128 if test else len(idx)).split(64):
            g = idx[i]
            pred = base(d, g, plans[i], detail=True)
            valid = d["old_time"][g] >= 0
            u = F.normalize(code.k(d["store"][g].float()), dim=-1) * valid[..., None]
            for name, t in [
                ("correct", u),
                ("wrong", torch.where((valid & valid.flip(1))[..., None], u.flip(1), u)),
            ]:
                if name == "wrong" and role != "dev":
                    continue
                q = (pred[-1].flatten(1, 3) @ t).half().float()
                feat = (q @ seq[i].transpose(1, 2)).reshape(*plans[i].shape, -1)
                out.setdefault(name, []).append(feat.half().numpy())
            out.setdefault("raw", []).append(pred[1].numpy())
        data = {k: np.concatenate(v) for k, v in out.items()}
        std = load(episodes.label("p", role, tag, seed))["raw"]
        np.testing.assert_allclose(data["raw"], std[: len(data["raw"])], atol=0.0001, rtol=0.001)
        if test:
            log("parity", role, s, data["correct"].shape)
            return
        save(key, **data)
        log(role, s, round(time.monotonic() - tic, 1))


def table(role, s):
    x = load("offers_p_" + role + ("_q" if role == "dev" else "_p"))
    return {k: torch.tensor(v) for k, v in {**x, **load(STEM + "_" + role + "_" + str(s))}.items()}


def apply(m, d, i, mode):
    base = d["raw"][i]
    v = d["correct" if mode == "empty" else mode][i].float()
    if mode == "empty":
        v = v * 0
    a = m.cmd(d["a"][i].long())
    y = base + m.head(torch.cat([v, base[..., None], a], -1)).squeeze(-1)
    return (y * 0.997 ** torch.arange(y.shape[-1])).sum(-1), y


@torch.no_grad()
def eval_all(m, d, mode):
    parts = [apply(m, d, i, mode) for i in torch.arange(len(d["e"])).split(128)]
    return tuple(torch.cat(v) for v in zip(*parts))


def teach(s, mode, tr, va):
    torch.manual_seed(s + 713)
    m = match.Match()
    opt = torch.optim.AdamW(list(m.cmd.parameters()) + list(m.head.parameters()), lr=0.001)
    lowest = np.inf
    hist = []
    for k in range(12):
        for j in torch.randperm(len(tr["e"])).split(96):
            opt.zero_grad(set_to_none=True)
            obj = episodes.objective(tr, j, apply(m, tr, j, mode))
            obj.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
        val = float(episodes.objective(va, torch.arange(len(va["e"])), eval_all(m, va, mode)))
        hist.append(val)
        if val < lowest:
            best = deepcopy(m.state_dict())
            lowest = val
            at = k
        if k - at >= 3:
            break
    torch.save(
        dict(state=best, hist=hist, epoch=at), RUN / f"value_{MODE + '_' if MODE else ''}{mode}_{s}.pt"
    )
    log("value", s, mode, at, lowest)
    m.load_state_dict(best)
    return m.eval()


def run():
    out = {}
    transfer = load("unstructured")
    for seed, s in enumerate(SEEDS):
        guard()
        tr, va, te = [table(k, s) for k in ("train", "valid", "dev")]
        for mode in ["correct", "empty"]:
            net = teach(s, mode, tr, va)
            tags = ["correct", "empty", "wrong"] if mode == "correct" else ["empty"]
            for k in tags:
                name = k if mode == "correct" else "self"
                out.setdefault(name, []).append(eval_all(net, te, k)[0].numpy())
        earlier = eval_all(fixed(s), te, "correct")[0].numpy()
        if MODE:
            out.setdefault("exercise", []).append(earlier)
            control = match.Match()
            control.load_state_dict(
                torch.load(RUN / f"value_correct_{s}.pt", map_location="cpu", weights_only=True)["state"]
            )
            out.setdefault("same_value", []).append(eval_all(control, te, "correct")[0].numpy())
            del tr, va, te
            continue
        before = transfer["full"][seed]
        log(
            "same weights check",
            s,
            np.mean(earlier.argmax(1) == before.argmax(1)),
            np.sqrt(np.mean((earlier - before) ** 2)),
        )
        assert np.mean(earlier.argmax(1) == before.argmax(1)) > 0.98
        del tr, va, te
    z = {k: np.stack(v) for k, v in out.items()}
    z["frozen"] = transfer["backbone"]
    y = transfer["y"]
    e = transfer["ep"]
    if MODE:
        first = load("utility_test")
        np.testing.assert_allclose(first["self"], z["self"], atol=1e-5, rtol=0.0001)
        z["previous"] = first["correct"]
    save(STEM + "_test", **z, y=y, e=e)
    results = {}
    for k, v in z.items():

        def payoff(q):
            return y[np.arange(len(e)), q.argmax(2)].mean(0)

        def errors(q):
            x = q - y
            c = x.mean(-1, keepdims=True)
            return ((x - c) ** 2).mean((0, 2))

        results[k] = dict(
            pay=se(e, payoff(z["correct"]), reference=payoff(v)),
            contrast=se(e, errors(z["correct"]), reference=errors(v)),
        )
        log(k, results[k]["pay"])
    write(STEM, results)


if __name__ == "__main__":
    if "--prepare" in sys.argv:
        for name in sys.argv[2:]:
            if not name.startswith("--"):
                inputs(name, "--test" in sys.argv)
    else:
        run()
