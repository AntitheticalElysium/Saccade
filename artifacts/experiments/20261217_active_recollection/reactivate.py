"""Does experience with irrelevant interactions recover the appropriate past scene?"""

from .core import torch, np, load, save, write, cat, log, RUN, SEEDS, guard, time, sys, se
from . import episodes, match, relate, stress
from torch.nn import functional as F
from copy import deepcopy


def cases(kind):
    rows = []
    features = []
    old = kind == "ordinary"
    steps = 36 if kind == "late" else 26
    if kind == "late":
        key, feat, n, step = "late_", "late_code_", 736, 8
    elif kind == "test":
        key, feat, n, step = "factor_", "factor_stim_", stress.N, 4
    elif old:
        key, feat, n, step = "education_", "baseline_code_", 640, 8
    else:
        key, feat, n, step = "attempt_", "attempt_code_", 640, 8
    for i in range(640 if kind == "late" else 0, n, step):
        v = load(f"{feat}{i:04d}")
        v.pop("event", None)
        features.append(v)
        for j in [i, i + 4] if old else [i]:
            r = load(f"{key}{j:04d}")
            if old:
                r.update(death=r["terminal"][:, 0], ok=r["keep"][:, 0], raw=r["raw"][:, 0])
            rows.append(
                dict(
                    ep=r["ep"],
                    serial=r["serial"],
                    g=r.get("group", np.zeros_like(r["ep"])),
                    ok=r["ok"],
                    a=r["plans"].astype(int),
                    pay=r["pay"][:, :steps],
                    past=r["past"][:, :steps],
                    raw=r["raw"],
                    death=r["death"],
                )
            )
    a = cat(rows)
    vm = cat(features)
    del features
    r = a["raw"] * ((a["death"].cumsum(-1) - a["death"]) == 0)
    idx = np.arange(len(r))
    assert (vm["t"] == steps).all()
    t = dict(
        e=a["serial"],
        ep=a["ep"],
        g=a["g"],
        t=vm["t"],
        ok=a["ok"],
        a=a["a"],
        r=r.mean(2).astype("f"),
        y=(r * 0.997 ** np.arange(5)).sum(-1).mean(2).astype("f"),
        opposite=idx ^ 2,
        flip=idx ^ 1,
    )
    return (
        t,
        dict(sensory=vm.pop("sensory"), command=a["past"], pay=a["pay"]),
        {k: torch.tensor(v) for k, v in vm.items()},
    )


@torch.no_grad()
def query(obs, tab, s, seed):
    net = episodes.sweep.rebuild("store:forecast_detach", seed, "p", "cpu")
    code = relate.binding(s, False)
    keys = []
    raw = []
    for i in torch.arange(len(tab["t"])).split(96):
        v = net(obs, i, torch.tensor(tab["a"][i]), detail=True)
        a = v[-1]
        sp = F.normalize(code.k(obs["store"][i].float()), dim=-1) * (obs["old_time"][i] >= 0)[..., None]
        keys.append((a.flatten(1, 3) @ sp).view(*a.shape[:-1], -1).half())
        raw.append(v[1])
    return dict(learned=torch.cat(keys).numpy(), score=torch.cat(raw).numpy())


def fitted(s):
    path = RUN / f"matching_{s}_learned.pt"
    m = match.Match()
    m.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)["state"])
    return m.eval()


def tune(model, tab, f, mask, s, name):
    model.requires_grad_(False)
    model.event.requires_grad_(True)
    model.null.requires_grad_(True)
    params = list(model.event.parameters()) + [model.null]
    assert sum(x.numel() for x in params) == 266
    g = torch.Generator().manual_seed(s + 405)
    opt = torch.optim.AdamW(params, lr=0.003, weight_decay=0.005)
    hist = []
    top = np.inf
    tr = torch.where(mask & (tab["e"] < 512))[0]
    va = torch.where(mask & (tab["e"] >= 512) & (tab["e"] < 640))[0]
    for k in range(20):
        for j in tr[torch.randperm(len(tr), generator=g)].split(96):
            opt.zero_grad(set_to_none=True)
            loss = episodes.objective(tab, j, model(tab, f, j))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            opt.step()
        score = float(episodes.objective(tab, va, match.predict(model, tab, f, va)))
        hist.append(score)
        if score < top:
            best = deepcopy(model.state_dict())
            at = k
            top = score
    model.load_state_dict(best)
    for k, u in fitted(s).state_dict().items():
        if not (k.startswith("event.") or k == "null"):
            assert torch.equal(best[k], u)
    log(s, name, len(tr), len(va), at, top)
    torch.save(dict(state=best, epoch=at, scores=hist), RUN / f"tuned_{name}_{s}.pt")
    return model.eval()


def pack(t, bank, q, s, k="base"):
    ids = np.arange(len(t["t"]))
    if k == "erased":
        bank = {**bank, "pay": bank["pay"] * 0}
    if k in ("field", "hud"):
        a = bank["sensory"].copy()
        j = (bank["command"] == 5).argmax(1)
        col = slice(0, 63) if k == "field" else slice(63, 81)
        a[ids, j, col] = a[t["opposite"], j, col]
        bank = {**bank, "sensory": a}
    if k == "redirect":
        r = bank["pay"].copy()
        np.argsort(bank["command"] == 5, kind="stable", axis=1)
        where = np.sort(np.where(bank["command"] == 5, np.arange(bank["pay"].shape[1])[None], TINF), 1)[:, :2]
        x = where[:, 0]
        other = where[:, 1]
        valid = other < TINF
        a = ids[valid]
        b = x[valid]
        c = other[valid]
        r[a, b], r[a, c] = r[a, c].copy(), r[a, b].copy()
        bank = {**bank, "pay": r}
    return match.pack(
        bank, q, t["t"], ids, t["opposite"], s, "learned", "switch" if k == "switch" else "intact", ids
    )


TINF = 99


def run():
    tic = time.monotonic()
    guard()
    data = {name: cases(name) for name in ["ordinary", "exposed", "test", "late"]}
    orig, extra = [data[k][0] for k in ("ordinary", "exposed")]
    for k in ["a", "ep", "e"]:
        np.testing.assert_array_equal(orig[k], extra[k][: len(orig[k])])
    paired = torch.tensor(orig["ok"] & extra["ok"][: len(orig["ok"])])
    for field in ["p", "fix", "past"]:
        if field == "fix":
            torch.testing.assert_close(data["ordinary"][2][field], data["exposed"][2][field][: len(paired)])
    log("prepared", round(time.monotonic() - tic, 1))
    for s, seed in zip(SEEDS, episodes.SEEDS):
        models = {"old": fitted(s)}
        for tag, (t, bank, obs) in data.items():
            q = query(obs, t, s, seed)
            x = {k: torch.tensor(v) for k, v in t.items()}
            f = pack(t, bank, q, s)
            if tag in ("ordinary", "exposed"):
                mask = torch.zeros(len(t["t"]), dtype=torch.bool)
                mask[: len(paired)] = paired
                models[tag] = tune(fitted(s), x, f, mask, s, tag)
            if tag in ("ordinary", "exposed"):
                continue
            output = {}
            for cond in ["base", "erased", "redirect", "switch", "field", "hud"]:
                b = f if cond == "base" else pack(t, bank, q, s, cond)
                for m, net in models.items():
                    key = m if cond == "base" else m + "_" + cond
                    output[key] = match.predict(net, x, b, torch.arange(len(t["t"])))[0].numpy()
            if tag == "test":
                ref = load("generalization")["intact"][SEEDS.index(s)]
                np.testing.assert_allclose(output["old"], ref, atol=0.0002, rtol=0.0002)
            save(f"taught_{tag}_{s}", **output)
            save(f"panel_{tag}", **t)
            log(tag, s, round(time.monotonic() - tic, 1))
    grade()


def grade():
    report = {}
    for tag in ("late", "test"):
        x = load(f"panel_{tag}")
        data = [load(f"taught_{tag}_{s}") for s in SEEDS]
        votes = {k: np.stack([v[k] for v in data]) for k in data[0]}
        take = (
            {"delayed": x["e"] >= 640}
            if tag == "late"
            else {name: x["g"] == j for j, name in enumerate(stress.TYPES)}
        )
        if tag == "late":
            held = np.flatnonzero(take["delayed"])
            x = {k: v[held] for k, v in x.items()}
            for k in ["flip", "opposite"]:
                x[k] -= held.min()
            votes = {k: v[:, held] for k, v in votes.items()}
            take = {"delayed": x["e"] >= 640}
        for name, mask in take.items():
            ok = mask & x["ok"]
            y = x["y"]
            truth = y.argmax(1)
            j = x["flip"]
            other = x["opposite"]
            clear = (np.ptp(y, axis=1) > 0.2) & ok
            valid = (
                clear
                & clear[j]
                & clear[other]
                & clear[other[j]]
                & (truth != truth[j])
                & (truth != truth[other])
                & (truth == truth[other[j]])
            )
            choice = {k: v.argmax(2) for k, v in votes.items()}

            def reward(k):
                return y[np.arange(len(y)), choice[k]].mean(0)

            def correct(k):
                return (choice[k] == truth).mean(0)

            output = {}
            for k in choice:
                z = correct(k)
                output[k] = dict(
                    pay=se(x["e"], reward(k), ok, reward("ordinary")),
                    accuracy=se(x["e"], z, valid, correct("ordinary")),
                    by_seed=(choice[k] == truth)[:, valid].mean(1),
                )
            report[name] = output
            log(
                name,
                [
                    (k, round(v["accuracy"]["mean"], 4))
                    for k, v in output.items()
                    if k
                    in ["ordinary", "exposed", "old", "exposed_erased", "exposed_redirect", "exposed_switch"]
                ],
            )
    write("negative", report)


if __name__ == "__main__":
    if "--grade" in sys.argv:
        grade()
    else:
        run()
