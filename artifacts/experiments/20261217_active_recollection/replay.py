"""Causal readout on the counterbalanced game trials. Use identical sensory noise and fixation across the four matched variants."""

from .core import (
    torch,
    np,
    C,
    M,
    DEV,
    world,
    LAST,
    load,
    save,
    log,
    exists,
    mod,
    time,
    sys,
    guard,
    peak,
    cat,
    write,
)
from .forks import CUTS, N, H
from .associate import geo

cap = mod(LAST + "capture")


def tape(v):
    n = len(v["ep"])
    gen = np.random.default_rng(179930 + int(v["serial"][0]))
    t = gen.integers(49, size=(n // 4, v["past"].shape[1] + 1)).repeat(4, 0)
    action = np.column_stack([v["past"], np.zeros(n, int)])
    prev = np.column_stack([np.full(n, -1, int), v["past"]])
    reward = np.column_stack([np.zeros(n), v["pay"]])
    terminal = np.column_stack([np.zeros(n, bool), v["end"]])
    pos = np.concatenate([np.zeros((n, 1, 2), int), v["move"]], 1).cumsum(1)
    d = dict(
        fixation=C.CENTRES.numpy()[t],
        action=action,
        prev_action=prev,
        reward=reward.astype("f"),
        terminated=terminal,
        position=pos,
        frames=v["images"],
    )
    return {k: torch.tensor(a, device=DEV) for k, a in d.items()}


def features(m, cfg, d, seed, check=False, limit=H, schedule=CUTS):
    n = d["frames"].shape[0]
    d = {k: v[:, : limit + 1] for k, v in d.items()}
    ts = torch.arange(limit + 1, device=DEV)[None].expand(n, -1)
    cuts = np.asarray([k for k in schedule if k <= limit])
    ask = [cuts] * n
    obs = m.perception(d["frames"], d["fixation"])
    b = m.belief
    ri, rs = m.record.scan(obs.p, ts == 0, m.record.zero(n, DEV))
    emb = b.percept_embed(obs, rs)
    tok = b.tokens(emb, *(d[k] for k in ("reward", "terminated", "action")))
    y = b(tok, b.initial(n, DEV))[0]
    prior = torch.cat([torch.zeros_like(y[:, :1]), y[:, 1::2][:, :-1]], 1)
    mem = m.denoiser.place
    den = m.denoiser
    P = 8

    def pad(x):
        return torch.cat([x[:, :1].expand(-1, P, *x.shape[2:]), x], 1)

    uid = pad(torch.ones_like(ts))
    valid = uid.bool()
    valid[:, :P] = False
    fix = pad(obs.fix)
    pos = pad(d["position"])
    run = mem.run(mem.empty(n, P, DEV), pos, pad(ts), fix, uid, valid, P)
    original = mem.solve
    saved = []

    def collect(i, *args):
        out = original(i, *args)
        saved.append(out[-1])
        return out

    mem.solve = collect
    try:
        z = tuple(pad(x) for x in obs.parts())
        gen = torch.Generator(device=DEV).manual_seed(seed)
        tc = cfg["edm"]["shortcut"]["context_signal"]
        tau = tc / den.k_max
        noisy = tuple(
            x * tau
            + (1 - tau)
            * torch.randn((n // 4, *x.shape[1:]), device=DEV, generator=gen).repeat_interleave(4, 0)
            for x in z
        )
        levels = torch.full_like(uid, M.shortcut_code(tc, den.k_max.bit_length() - 1, den.k_max))
        den(
            noisy,
            levels,
            pad(d["prev_action"]),
            (pad(b.memory(prior)), pad(ri)),
            fix,
            uid,
            valid,
            run,
            pos=pos,
        )
    finally:
        mem.solve = original
    a, (lane, t), err = cap.cache(mem, run, saved, obs.p, ask, geo, None, check)

    def take(x):
        return x[lane, t].half().cpu().numpy()

    past = d["prev_action"][lane[:, None], t[:, None] - torch.arange(7, -1, -1, device=DEV)]
    # The original cue and camera footprint are useful for audits. No actual prior award label goes to a policy.
    return dict(
        **a,
        fix=take(obs.fix),
        p=take(obs.p),
        v=take(obs.v),
        g=take(obs.g),
        rec=take(b.record_in[0](rs)),
        b=take(y[:, ::2]),
        pre=take(prior),
        past=past.cpu().numpy(),
        t=t.cpu().numpy(),
        pos=d["position"][lane, t].cpu().numpy(),
        check=err,
    )


@torch.no_grad()
def run(test):
    torch.cuda.set_per_process_memory_fraction(0.42)
    m, cfg, _ = world()
    # Use the native acquisition path the three old heads were trained on.
    tic = time.monotonic()
    stats = []
    for lo in range(0, 1 if test else N, 4):
        target = f"stim_{lo:04d}"
        if not test and exists(target):
            continue
        guard()
        v = load(f"game_{lo:04d}")
        x = tape(v)
        results = []
        for k in range(0, len(v["ep"]), 4):
            d = {a: b[k : k + 4] for a, b in x.items()}
            seed = 827341 + lo * 10 + k
            a = features(m, cfg, d, seed, test)
            err = a.pop("check")
            if test:
                d["action"][:, CUTS[0]] = 11
                d["frames"][:, CUTS[0] + 1 :] = 0
                d["position"][:, CUTS[0] + 1 :] += 30
                b = features(m, cfg, d, seed, True)
                b.pop("check")
                earlier = a["t"] == CUTS[0]
                diff = {
                    name: float(abs(w[earlier].astype(float) - b[name][earlier]).max())
                    for name, w in a.items()
                }
                assert all(
                    delta == 0 or name == "store" and delta <= 0.125 for name, delta in diff.items()
                ), diff
                stats.append(dict(prefix=diff, solve=err))
                log(err, diff, peak())
                break
            results.append(a)
        if not test:
            save(target, **cat(results))
        if lo % 32 == 0:
            log(lo, N, round(time.monotonic() - tic, 2), peak())
    if test:
        write("game_check", stats)


if __name__ == "__main__":
    run("--test" in sys.argv)
