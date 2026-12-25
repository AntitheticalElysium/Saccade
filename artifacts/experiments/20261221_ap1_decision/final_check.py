"""Check the fitted forecast adapter without changing it. Only already-completed lives are disrupted."""

from output import (
    I,
    torch,
    DEV,
    np,
    cache,
    json,
    setup,
    Correction,
    T,
    F,
    score,
    data,
    time,
)
from scan import expose
from outcomes import R
from prior import memory


def read(net, x, y, l, yy, mode):
    h = net.n(x)
    q = net.query(h).softmax(-1)
    k = net.key(h).softmax(-1)
    ch = y.unique()
    u = expose(q, k, y, l, "all", ch, "mean" if mode == "flat" else "intact")
    if mode == "break":
        # Only substitute the events known before this life. Keep the full normalizing mass.
        _, t, _ = x.shape
        step = torch.arange(t, device=DEV)[None].expand_as(l)
        start = torch.where(l != F.pad(l[:, :-1], (1, 0), value=-1), step, 0).cummax(1).values
        end = torch.maximum(start, step - 5)
        pref = F.pad(k.double().cumsum(1), (0, 0, 1, 0))
        rows = torch.arange(len(x), device=DEV)[:, None]
        mass = lambda loc: (pref[rows, loc] * q).sum(-1)
        frac = mass(start) / mass(end).clamp_min(1.0e-12)
        real = memory(q, k, y, l, "address")
        wrong = memory(q, k, yy, l, "address")
        u = (u + frac.float()[:, :, None] * (wrong - real)).clamp_min(0)
    return x + net.read(torch.cat([h, 16 * ((u + 1.0e-9).sqrt() - np.sqrt(1.0e-9))], 2))


@torch.no_grad()
def verify(m, d):
    H, l, r, done, y = d
    rng = np.random.default_rng(93007)
    perm = np.broadcast_to(np.arange(5000), (96, 5000)).copy()
    for i, a in enumerate(l.cpu().numpy()):
        for life in np.unique(a):
            take = np.flatnonzero(a == life)
            perm[i, take] = rng.permutation(take)
    pix = torch.tensor(perm, device=DEV)
    assert torch.equal(l.gather(1, pix), l)
    yy = y.gather(1, pix)
    trials = {}
    drift = []
    for seed in (53782, 53783, 53784):
        net = Correction().to(DEV)
        net.load_state_dict(torch.load(cache / f"output_all_{seed}.pt", map_location=DEV, weights_only=True))
        net.eval()
        got = {}
        for ids in np.split(np.arange(96), 16):
            x = H[ids].float().to(DEV)
            a = l[ids]
            for mode in ("intact", "flat", "break"):
                h = read(net, x, y[ids], a, yy[ids], mode)
                with T.autocast(DEV, m.cfg):
                    rew = r[ids]
                    lp = m.outcome.reward_logp(h, rew)
                    cont = F.logsigmoid(
                        torch.where(done[ids], -1.0, 1.0) * m.outcome.cont_logit(h, rew).float()
                    )
                got.setdefault(mode, []).append((lp + cont).cpu().numpy())
        got = {k: np.concatenate(v) for k, v in got.items()}
        truth = np.load(cache / f"output_all_{seed}.npz")["dev_intact"].sum(2)
        drift.append(float(np.abs(truth - got["intact"]).mean()))
        assert drift[-1] < 0.0001
        assert np.array_equal(got["intact"][l.cpu().numpy() == 1], got["break"][l.cpu().numpy() == 1])
        for mode in ("flat", "break"):
            trials.setdefault(mode, []).append(got["intact"] - got[mode])
    score({k: np.stack(v) for k, v in trials.items()}, "binding_output")
    return drift


def bench(m, net, data, TIME=24):
    h, life, r, done, y = data
    first = life != F.pad(life[:, :-1], (1, 0), value=-1)

    def now():
        torch.cuda.synchronize()
        return time.monotonic()

    out = {}
    for s, n in ((64, 8), (256, 2)):
        d = {}
        histories = []
        for turn in range(TIME + 4):
            start = (turn * s) % 4352
            stop = start + s
            if start == 0:
                histories = []
            for mode in ["active", "native"] if turn % 2 else ["native", "active"]:
                net.zero_grad(set_to_none=True)
                micro = 16 // n
                buf = []
                for i in range(micro):
                    sl = slice(i * n, (i + 1) * n), slice(start, stop)
                    buf.append((h[sl].float().to(DEV).requires_grad_(), first[sl], y[sl], r[sl], done[sl]))
                t0 = now()
                for i, (x, flag, target, obs, died) in enumerate(buf):
                    b = x
                    if mode == "active":
                        hidden = net.n(x)
                        q, k = net.query(hidden).softmax(2), net.key(hidden).softmax(2)
                        value, carry = I.receive(
                            q, k, target, flag, "all", histories[i] if len(histories) > i else None, "intact"
                        )
                        if i == len(histories):
                            histories.append(carry)
                        else:
                            histories[i] = carry
                        b = b + net.read(
                            torch.cat([hidden, 16 * ((value + 1.0e-9).sqrt() - np.sqrt(1.0e-9))], 2)
                        )
                    with T.autocast(DEV, m.cfg):
                        ll = m.outcome.reward_logp(b, obs)
                        co = F.logsigmoid(torch.where(died, -1.0, 1.0) * m.outcome.cont_logit(b, obs).float())
                    (-(ll + co).mean() / micro).backward()
                dt = now() - t0
                assert all(z[0].grad is not None for z in buf)
                if mode == "active":
                    assert net.key.weight.grad is not None
                if turn >= 4:
                    d.setdefault(mode, []).append(dt)
        diff = np.asarray(d["active"]) - d["native"]
        out[str(s)] = dict(median=float(np.median(diff)), seconds=float(np.mean(diff)), times=d)
    return out


if __name__ == "__main__":
    setup()
    m = I.model("control", DEV)
    dev = data(m, 37, 41)
    result = verify(m, dev)
    net = Correction().to(DEV)
    net.load_state_dict(torch.load(cache / "output_all_53782.pt", map_location=DEV, weights_only=True))
    timings = bench(m, net, dev)
    print(result, [(k, d["median"]) for k, d in timings.items()], flush=True)
    (R / "forecast_cost.json").write_text(
        json.dumps(dict(score_parity=result, timings=timings), indent=1) + "\n"
    )
