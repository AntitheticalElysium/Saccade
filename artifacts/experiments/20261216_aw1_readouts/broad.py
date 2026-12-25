"""All-direction, five-step stress test on the 192 original dream starts. No endpoint-based selection."""

from .common import C, np, torch, guard, save, archive, dump, log, measure, OUT
from .starts import roots, restore
from .query_bank import read_here, locomotion
from .fit import rebuild, SEEDS
from .access import Access, prep
import time
import sys


@torch.no_grad()
def capture():
    guard()
    m, _, _ = C.make()
    table = roots(C.Data())
    emp = locomotion()
    acts = torch.where(emp.any(1))[0]
    for h in range(48):
        path = OUT / f"prefix{h:03d}.pt"
        if (OUT / f"broad{h:03d}.npz").exists():
            continue
        guard()
        tic = time.monotonic()
        while not path.exists():
            if time.monotonic() - tic > 2250:
                raise TimeoutError(path)
            time.sleep(5)
        st, take = restore(m, path)
        t = torch.as_tensor(table[take, 1:2] - 1)
        v0 = read_here(m, st, t, st.pos)
        # Four conditional poses, assuming success for commands strictly before the query.
        plans = [[v0] + [read_here(m, st, t, st.pos + r * emp[a]) for r in range(1, 5)] for a in acts]
        out = torch.stack([torch.stack(q, 1) for q in plans], 1)
        assert not (out[:, :, :1] != v0[:, None, None]).any()
        save(
            f"broad{h:03d}",
            idx=take,
            start=table[take],
            world=st.world.numpy(),
            p=st.p.numpy(),
            value=out.numpy(),
        )
        if h % 4 == 0 or h == 47:
            log(h, round(time.monotonic() - tic, 2))


def score(z, d, e, splits):
    values = {}
    for tag, v in z.items():
        s = np.stack(v)
        path = s.cumprod(3)
        j = path[:, :, :, -1].argmax(-1)
        t = np.arange(len(e))
        V = {k: y[t, j].mean(0) for k, y in d.items() if k in ("success", "moves", "reward")}
        V["brier"] = ((path[:, :, :, -1] - d["success"]) ** 2).mean((0, 2))
        V["calibration"] = path[:, :, :, -1].mean((0, 2)) - d["success"].mean(1)
        values[tag] = V
    res = {}
    for k, metrics in values.items():
        ref = "visible_prior" if k.startswith("visible_") else "repeat"
        if k.startswith("visible_query"):
            ref = "visible_query_empty"
        if k.startswith("forecast_query"):
            ref = "forecast_query_empty"
        res[k] = {
            part: {name: measure(e, w, mask, values[ref][name]) for name, w in metrics.items()}
            for part, mask in splits.items()
        }
        log(k, [round(float(x.mean()), 4) for x in metrics.values()])
    return res


@torch.no_grad()
def report():
    guard()
    m, _, _ = C.make()
    z = C.combine([archive(f"broad{k:03d}") for k in range(48)])
    take = z["idx"].argsort()
    np.testing.assert_array_equal(z["idx"][take], np.arange(192))
    d = {k: torch.as_tensor(v[take]) for k, v in z.items()}
    g = archive("broad_games")
    ep = g["rows"][:, 0]
    np.testing.assert_array_equal(d["start"].numpy() - [0, 1], g["rows"][:, :2])
    emp = locomotion()
    acts = torch.where(emp.any(1))[0]
    np.testing.assert_array_equal(g["rows"][:, 3:] + 1, np.tile(acts.numpy(), (len(ep), 1)))
    live = (g["stop"].cumsum(-1) - g["stop"]) == 0
    moves = (g["steps"] != 0).any(-1) & live
    hit = moves.all(-1)
    truth = dict(
        success=hit.mean(-1),
        moves=moves.sum(-1).mean(-1),
        reward=(g["reward"] * live * (0.997 ** np.arange(5))).sum(-1).mean(-1),
    )
    unshared = ~np.isin(ep, archive("pair_games")["rows"][:, 0])
    varied = np.ptp(truth["success"], 1) > 0
    masks = dict(
        all=np.ones(len(ep), bool), separate=unshared, discriminating=varied, separate_mixed=unshared & varied
    )
    forecasts = {}

    def add(k, x):
        forecasts.setdefault(k, []).append(x.numpy())

    loc = m.denoiser.place.location
    views = loc.world.nonzero()[:, 0]
    sight = loc.sightings(loc.phase(torch.zeros(1, 2)))[0]
    # The test controls are learned from experience. Exact coordinates only audit the evaluator.
    V = d["value"]
    count = len(ep)
    a = acts[None, :, None].expand(count, -1, 5).flatten()
    files = {}
    # Re-evaluate the prior in fp32. Subtracting two saved fp16 values can retain a rounding trace of the true content.
    startposes = torch.empty(count, 2, dtype=torch.long)
    for step in range(48):
        st, ii = restore(m, OUT / f"prefix{step:03d}.pt")
        startposes[ii] = st.pos[:, 0].long()
    coords = startposes[:, None, None, :] + emp[acts][None, :, None, :] * torch.arange(5)[None, None, :, None]
    mem = m.denoiser.place
    phase = loc.phase(coords)
    zero = torch.cat(
        [
            (mem.feature(s, phase) @ store.W2_0.T).unflatten(-1, (-1, mem.c))[..., :81, :]
            for s, store in enumerate(mem.stores)
        ],
        -1,
    )
    empty = torch.cat((zero, torch.zeros_like(zero)), -1).half()
    for seed in SEEDS[:2]:
        body = rebuild("motion", "world", seed)
        body.load_state_dict(
            torch.load(OUT / f"mixed_world_{seed}.pt", weights_only=True, map_location="cpu")
        )
        bar = body(dict(second=d["world"].repeat_interleave(4, 0)), acts.repeat(count)).softmax(1)
        importpath = OUT / f"effect{seed}.pt"
        base = torch.load(importpath, map_location="cpu", weights_only=True)
        from .evaluate import rawcode

        stay = np.where((rawcode() == 0).all(1))[0].item()
        initial = (1 - bar[:, stay]).reshape(count, 4)
        add("repeat", initial[:, :, None].expand(-1, -1, 5))
        select = base["att"][acts].argmax(1)
        virtual = emp[acts, None] * torch.arange(5)[None, :, None]
        query = loc.phase(virtual) + loc.psi[select, None]
        match = torch.cat([query.cos(), query.sin()], -1) @ sight.T / loc.W.shape[0]
        best, idx = match.max(-1)
        visible = best.double() > m.denoiser.place.null
        src = views[idx]
        files["slot"] = src.numpy()
        files["present"] = visible.numpy()
        sensor = Access("sensor")
        sensor.load_state_dict(base["weights"]["sensor"]["params"])
        sensor.eval()
        raw = sensor(d["p"][:, src].reshape(-1, 16).float(), a).sigmoid().view(count, 4, 5)

        def predict(value, state, k):
            net = Access(k)
            net.load_state_dict(state["weights"][k]["params"])
            net.eval()
            x = prep(value.flatten(0, 2), a, k, state["att"])
            return (
                torch.cat([net(u.float(), b) for u, b in zip(x.split(256), a.split(256))])
                .sigmoid()
                .view(count, 4, 5)
            )

        def first(q):
            v = q.clone()
            v[:, :, 0] = initial
            return v

        q = predict(V, base, "att")
        swapped = q.roll(1, 0)
        prior = predict(empty, base, "att")
        other = torch.load(OUT / f"transfer{seed}.pt", map_location="cpu", weights_only=True)
        add("forecast", first(q))
        add("forecast_att", first(predict(V, other, "att")))
        q2 = predict(V, other, "query")
        null2 = predict(empty, other, "query")
        add("forecast_query", first(q2))
        add("forecast_query_empty", first(null2))
        add("forecast_query_wrong", first(q2.roll(1, 0)))
        add("visible_query", first(torch.where(visible, raw, q2)))
        add("visible_query_empty", first(torch.where(visible, raw, null2)))
        add("visible_query_wrong", first(torch.where(visible, raw, q2.roll(1, 0))))

        add("forecast_prior", first(prior))
        add("forecast_wrong", first(swapped))
        for k, u in [
            ("bank", q),
            ("wrong", swapped),
            ("prior", prior),
            ("constant", torch.full_like(q, 0.5)),
        ]:
            add("visible_" + k, first(torch.where(visible, raw, u)))
    results = score(forecasts, truth, ep, masks)
    report = dict(
        counts={k: int(v.sum()) for k, v in masks.items()},
        means={k: float(v.mean()) for k, v in truth.items()},
        best=float(truth["success"].max(-1).mean()),
        rows=results,
    )
    save("broad", **files, ep=ep, **masks, **truth, **{k: np.stack(v) for k, v in forecasts.items()})
    dump("broad", report)


if __name__ == "__main__":
    if "--report" in sys.argv:
        report()
    else:
        capture()
