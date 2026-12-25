"""A single chronological context sequence and interventions on its current place reads."""

from .common import C, guard, log, np, torch, OUT, data, gather, save
import sys
import time
import resource

M = C.M
T = 128


def select(cfg, role):
    rng = np.random.default_rng(816295)
    dev = role == "dev"
    d = data(cfg, dev)
    eligible = np.flatnonzero([e.T >= T for e in d[0]])
    if dev:
        # Keep out the actual engine panel for an independent test.
        held = np.load(C.OUT / "engine.npz")["choices"][:, 0].astype(int)
        eligible = np.setdiff1d(eligible, held)
    order = rng.permutation(eligible)
    return d, {"train": order[:240], "val": order[240:288], "dev": order[:96]}[role]


def baseline(den, position, fix):
    mem = den.place
    ph = mem.location.phase(position)
    return {i: mem.tokens(mem.feature(i, ph) @ store.W2_0.T, fix) for i, store in enumerate(mem.stores)}


def convert(mem, reads, fix):
    return {
        k: mem.tokens(torch.cat((v[:, :, :81], v[:, :, 90:]), 2).flatten(-2), fix) for k, v in reads.items()
    }


def packed(z):
    return z.half().numpy()


@torch.no_grad()
def compute(m, c, seed, arms, validate=False, ablate=None):
    n, length = c["action"].shape
    L = length - 1
    den = m.denoiser
    b = m.belief
    mem = den.place
    fix = c["fixation"][:, :L]
    obs = m.perception(c["frames"][:, :L], fix)
    rf, rs = m.record.scan(obs.p, c["first"][:, :L], m.record.zero(n, C.CPU))
    clean = b.percept_embed(obs, rs)
    del rs
    y, _ = b(b.tokens(clean, *(c[k][:, :L] for k in ["reward", "terminated", "action"])), b.initial(n, C.CPU))
    now = y[:, 0::2]
    pred = y[:, 1::2]
    past = torch.cat((torch.zeros_like(pred[:, :1]), pred[:, :-1]), 1)
    bm = b.memory(past)
    pos, ts, uid, valid, a = [c[k][:, :L] for k in ("position", "ts", "episode", "valid", "prev_action")]

    def pad(v):
        return torch.cat([v[:, :1].expand(-1, 8, *v.shape[2:]), v], dim=1)

    allowed = pad(valid)
    allowed[:, :8] = False
    run = mem.run(mem.empty(n, 8, C.CPU), pad(pos), pad(ts), pad(fix), pad(uid), allowed, 8)
    world = M.PlaceReads(mem, {})

    def context(layer, state):
        s = layer // mem.share
        if s not in world.reads:
            val = mem.chunk(s, pad(state[:, :, : M.NT]), run)
            world.reads[s] = mem.tokens(val[:, 8:], fix)
        return world(layer, state)

    tc = m.cfg["edm"]["shortcut"]["context_signal"]
    code = torch.full_like(a, M.shortcut_code(tc, den.k_max.bit_length() - 1, den.k_max))
    noise = M.context_noise(obs.parts(), tc / den.k_max, torch.Generator().manual_seed(seed))
    x, space = den.embed(noise, (bm, rf), fix)
    clean_tok, _ = den.embed(obs.parts(), (bm, rf), fix)
    cond = den.conds(code, a)
    win = den._window(L, uid, valid, C.CPU)
    ang = den.time_angles(torch.arange(L), pos, fix)

    def core(archive, ctx=None):
        h = x
        kv = {}
        for i, blk in enumerate(den.blocks):
            frozen = ctx[i] if blk.temporal and ctx is not None else None
            args = (ang, win, None, den.phys) if blk.temporal else (space, None, None, den.phys)
            h, z = blk(h, cond, *args, ctx=frozen, place=lambda u: archive(i, u))
            if blk.temporal:
                kv[i] = z
        return h, kv

    factual, kv = core(context)
    empty = baseline(den, pos, fix)
    info = dict(
        b=now.numpy(),
        post=pred.numpy(),
        p=packed(obs.p),
        v=packed(obs.v),
        g=packed(obs.g),
        fix=fix.numpy(),
        pos=pos.numpy(),
        movement=(c["position"][:, 1:] - pos).numpy(),
        target=c["action"][:, :L].numpy(),
        expert=c["expert"].numpy(),
        raw=packed(clean_tok),
        world=packed(factual),
        read=packed(torch.cat([world.reads[k][:, :, :81] for k in range(4)], -1)),
        direct=packed(torch.cat([(world.reads[k] - empty[k])[:, :, :81] for k in range(4)], -1)),
        supported=(~run.unsupported[:, 8:, :63]).numpy(),
    )
    variations = {"empty": empty}
    if ablate is not None:
        remove, audit = ablate(torch.as_tensor(info["supported"]))
        info.update(audit)
        for key, mask in remove.items():
            mask = torch.nn.functional.pad(mask, (0, 18))
            gate = torch.cat([mask, mask.gather(2, M.window(fix)), torch.zeros(n, L, 1, dtype=torch.bool)], 2)
            variations[key] = {k: torch.where(gate[..., None], empty[k], v) for k, v in world.reads.items()}
    if "foreign" in arms:
        # Preserve the recipient pose prior, support, fixation and history. Substitute the other episode's content.
        donor = convert(mem, {k: (v - empty[k]).roll(1, 0) for k, v in world.reads.items()}, fix)
        valid_cells = (~run.unsupported[:, 8:, :81]) & mem.location.world
        replace = valid_cells & valid_cells.roll(1, 0)
        replace = torch.cat(
            [replace, replace.gather(2, M.window(fix)), torch.zeros(n, L, 1, dtype=torch.bool)], 2
        )
        variations["foreign"] = {
            k: torch.where(replace[..., None], empty[k] + v, world.reads[k]) for k, v in donor.items()
        }
        info["swapped"] = replace[:, :, :81].numpy()
    for key in arms:
        result, _ = core(M.PlaceReads(mem, variations[key]), kv)
        info[key] = packed(result)
        del result
    if validate:
        resident, _ = core(M.PlaceReads(mem, world.reads), kv)
        torch.testing.assert_close(resident, factual, rtol=1.0e-5, atol=1.0e-5)
        check_stream(m, c, obs, rf, now, pred, bm, noise, factual, world, info)
    assert all(np.isfinite(v).all() for v in info.values())
    return info


def check_stream(m, c, obs, rf, now, pred, bm, noise, factual, world, info):
    n, L = now.shape[:2]
    den = m.denoiser
    memo = M.PlaceStream(den.place, n, C.CPU)
    cache = den.new_cache()
    captured = []
    h = den.blocks[-1].register_forward_hook(lambda module, x, y: captured.append(y[0]))
    for j in range(L):
        sl = slice(j, j + 1)
        pos = c["position"][:, sl]
        memo.read(pos, c["ts"][:, sl], c["episode"][:, sl], obs.fix[:, sl])
        cache = M.context_pass(
            den,
            tuple(v[:, sl] for v in obs.parts()),
            c["prev_action"][:, sl],
            (bm[:, sl], rf[:, sl]),
            obs.fix[:, sl],
            cache,
            m.cfg,
            prepared=tuple(v[:, sl] for v in noise),
            place=memo,
            pos=pos,
        )
    h.remove()
    diff = (torch.cat(captured, 1) - factual).abs()
    log("streaming vs chunk", diff.max().item(), diff.square().mean().sqrt().item())
    assert diff.square().mean().sqrt() < 0.001
    j = L // 2
    fork = {k: v.clone() for k, v in c.items()}
    fork["action"][:, j:] = (fork["action"][:, j:] + 1) % 17
    fork["prev_action"][:, j + 1 :] = fork["action"][:, j:-1]
    fork["frames"][:, j + 1 :] = 0
    fork["position"][:, j + 1 :] += 1
    short = compute(m, fork, 91402, ["empty"])
    result = {}
    for tag in ["b", "raw", "world", "empty", "p"]:
        diff = abs(short[tag][:, : j + 1].astype(float) - info[tag][:, : j + 1])
        result[tag] = float(diff.max())
        assert result[tag] < 1.0e-4
    assert not np.allclose(short["post"][:, j], pred[:, j])
    log("prefix and action-label swap", result)


def run(role, begin, end):
    guard()
    m, cfg, _ = C.make()
    d, order = select(cfg, "dev" if role == "pilot" else role)
    if role == "pilot":
        for length in [23, T]:
            tic = time.monotonic()
            c = gather(d, order[:2], length)
            out = compute(m, c, 91402, ["empty", "foreign"], validate=length == 23)
            log(
                "profile",
                length,
                time.monotonic() - tic,
                resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20,
                out["world"].shape,
            )
        return
    for j in range(begin, min(end, len(order)), 2):
        if (OUT / f"{role}{j:03d}.npz").exists():
            continue
        guard()
        ids = order[j : j + 2]
        tic = time.monotonic()
        c = gather(d, ids, T)
        s = compute(m, c, 91402 + int(j), ["empty"] + (["foreign"] if role == "dev" else []))
        save(f"{role}{j:03d}", e=ids, **s)
        log(
            role,
            j,
            len(order),
            round(time.monotonic() - tic, 2),
            round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 2),
        )


if __name__ == "__main__":
    run(sys.argv[1], *(list(map(int, sys.argv[2:])) or [0, 10000]))
