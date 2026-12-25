"""Paired, factual single-look interventions. No learning, gradients, policy actions or recursive world sampling."""

from fresh import ROOT, RUN, P, gpu_check
import sys, time
from types import SimpleNamespace as NS
from copy import copy
import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, str(P / "20261218_memory_in_belief"))
import evaluate as E
from evaluate import T, R, S, M, MM, DEV
import layout, encode
from saccade import chooser as C

layout.RUN = R.RUN = RUN
SEED = 479661
ARMS = [
    "chosen",
    "alternative",
    "blur_chosen",
    "blur_alternative",
    "target",
    "miss",
    "belief_A_archive_B",
    "belief_B_archive_A",
    "alternative_keep_A_transition",
    "repeat",
    "blur_target",
    "blur_miss",
]


def gpu(x):
    return torch.as_tensor(x, device=DEV)


def todev(a):
    return torch.tensor(np.array(a), device=DEV)


def gen(seed):
    return torch.Generator(device=DEV).manual_seed(int(seed))


def blur(px, dim):
    v = M.cell_pixels(px).reshape(-1, 7, 7, 3).permute(0, 3, 1, 2).float()
    v = F.adaptive_avg_pool2d(v, dim).round()
    q = F.interpolate(v, (7, 7), mode="bilinear", align_corners=False).round().byte().permute(0, 2, 3, 1)
    return q.reshape(-1, 3, 3, 7, 7, 3).transpose(2, 3).reshape(-1, 21, 21, 3)


def inputs(x, m):
    assert not m.record.fovea
    b = m.belief
    z = x.z
    first, reward, done, act = [todev(z[k]) for k in ("first", "reward", "done", "act")]
    e = MM.Experience(x, z)
    now = torch.arange(x.n, device=DEV)
    store = MM.store_context(b, [e], now[None], torch.ones_like(now[None], dtype=torch.bool))
    # The S4D record consumes only the fixed periphery. Scan once per world.
    record = m.record.zero(1, DEV)
    compact = []
    with T.autocast(DEV, m.cfg):
        for j in now.split(128):
            _, after = m.record.scan(x.p[None, j].float(), first[None, j], record)
            record = after[:, -1].clone()
            compact.append(b.record_in(after)[0])
            del after
        sensory = MM.sensory(b, M.Percept(x.p.float(), x.g.float(), x.v.float(), x.fix))
        rec = torch.cat(compact)
        emb = sensory + rec
        tokens = b.tokens(emb[None], reward[None].float(), done[None], act[None].long())
    return NS(
        tokens=tokens,
        sens=sensory,
        rec=rec,
        first=first,
        reward=reward.float(),
        done=done,
        act=act.long(),
        store=store,
        e=e,
    )


def set_transition(k, v, ix, t, sens, glimpse, fix):
    # Replace the one raw observation in BOTH transitions. No change to actions or outcomes.
    window = (fix[:, 0] - 1) * 7 + fix[:, 1] - 1
    detail = torch.cat([glimpse.flatten(1).float(), F.one_hot(window, 49)], 1)
    for shift, offset in [(0, 0), (-1, 1)]:
        k[ix, t + shift, 256 * offset : 256 * (offset + 1)] = sens.to(k.dtype)
        start = MM.OBS * offset + 81 * 16
        v[ix, t + shift, start : start + 625] = detail.to(v.dtype)


def fork(m, x, u, t, g, fix, archive, chunk=128, raw=False):
    # Re-run the entire belief in every branch with a private store. Reuse only fixed encoder and S4D results.
    b = m.belief
    n = len(t)
    ix = torch.arange(n, device=DEV)
    with T.autocast(DEV, m.cfg):
        sens = MM.sensory(b, M.Percept(x.p[t].float(), g.float(), x.v[t].float(), fix))
        tok = u.tokens.expand(n, -1, -1).clone()
        e = sens + u.rec[t]
        tok[ix, 2 * t] = b.tokens(e[:, None], u.reward[t, None], u.done[t, None], u.act[t, None])[:, 0].to(
            tok.dtype
        )
        a = u.store
        k = a.key_in.repeat(n, 1, 1)
        v = a.val_in.repeat(n, 1, 1)
        set_transition(k, v, ix, t, sens[archive], g[archive], fix[archive])
        if raw:
            return k, v, tok
        carry = b.initial(n, DEV)
        out = torch.zeros(n, x.n + 1, 256, device=DEV)
        for sl in torch.arange(x.n, device=DEV).split(chunk):
            end = int(sl[-1]) + 1
            begin = end - len(sl)
            lim = max(1, min(end - 1, x.n - 1))
            b.store = NS(
                mask=a.mask[:, begin:end, :lim].expand(n, -1, -1),
                earlier=a.earlier[:, begin:end, :lim].expand(n, -1, -1),
                key_in=k[:, :lim],
                val_in=v[:, :lim],
                force=None,
            )
            seq = u.first[begin:end].long().cumsum(0)[None].repeat_interleave(2, 1).expand(n, -1).contiguous()
            y, carry = b(tok[:, begin * 2 : end * 2].contiguous(), carry, seq)
            out[:, begin + 1 : end + 1] = y[:, 1::2].float()
        b.store = None
        return out[:, :-1] * (~u.first[None, :, None])


def prepare(m, x, sites, u, verify):
    centres = C.CENTRES.to(DEV)
    s = todev(sites["s"]).long()
    loc = todev(np.stack([sites[k] for k in ("i", "b", "i", "b", "h", "j", "b", "i", "h", "j")])).long()
    loc[4:6] = torch.where(loc[4:6] < 0, loc[:2], loc[4:6])
    loc[8:] = loc[4:6]
    fix = centres[loc]
    assert torch.equal(fix[0], x.fix[s])
    crops = M.crop(x.rgb[s].expand(len(fix), -1, -1, -1, -1), fix)
    crops[2:4] = blur(crops[2:4].flatten(0, 1), m.perception.acuity).view_as(crops[2:4])
    crops[8:] = blur(crops[8:].flatten(0, 1), m.perception.acuity).view_as(crops[8:])
    with T.autocast(DEV, m.cfg):
        g = m.perception.sharp(crops.flatten(0, 1)).half().unflatten(0, loc.shape)
    assert torch.equal(g[0], g[7]) and torch.equal(g[1], g[6])
    err = (g[0].float() - x.g[s].float()).square().mean().sqrt()
    assert err < (0.002 if DEV.type == "cuda" else 0.01), err
    g[0] = g[7] = x.g[s]
    # Same encoder noise across the six possible observations. No change to the other writes.
    val = torch.stack(
        [
            encode.project(m, x.p[s], g[i], x.v[s], fix[i], gen(SEED + x.world))[0].transpose(1, 2)
            for i in [0, 1, 2, 3, 4, 5, 8, 9]
        ]
    )
    allbp = []
    for j in range(len(s)):
        bp = fork(m, x, u, s[j].repeat(10), g[:, j], fix[:, j], gpu([0, 1, 2, 3, 4, 5, 0, 7, 8, 9]))
        assert torch.equal(bp[0], bp[7])
        assert (bp[:, : int(s[j]) + 1] == bp[0:1, : int(s[j]) + 1]).all()
        a = int(s[j])
        end = min(a + 5, int(np.searchsorted(x.z["life"], x.z["life"][a], side="right")))
        assert torch.equal(bp[1, :end], bp[6, :end])
        allbp.append(bp)
    bp = torch.stack(allbp, 1)
    if verify:
        test = E.beliefs(m, x, u.e)[0]
        ref = (bp[0, 0] - test).square().mean().sqrt().item()
        print("Mamba reference RMS", ref, "sharp RMS", float(err), flush=True)
        assert ref < 0.018
        alt = copy(x)
        alt.g = x.g.clone()
        alt.fix = x.fix.clone()
        alt.g[s[0]] = g[1, 0]
        alt.fix[s[0]] = fix[1, 0]
        exp = MM.Experience(alt, x.z)
        kk, vv, _ = fork(m, x, u, s[:1], g[1, :1], fix[1, :1], gpu([0]), raw=True)
        assert torch.equal(vv[0], exp.val)
        assert (E.beliefs(m, alt, exp)[0] - bp[1, 0]).square().mean().sqrt() < 0.018
    return NS(fix=fix, g=g, val=val, bp=bp)


def context(m, x, s, t, g, fix, bp, seed):
    """Same eight-frame live context as Phase 3 evaluation. All arms share context corruption."""
    den = m.denoiser
    n = len(fix)
    times = torch.arange(t - 8, t + 1, device=DEV)
    assert t - 8 >= x.first[t]
    p = times[:8]
    rec = R.records(x, m, times)[None]
    prev = x.prev[p][None].expand(n, -1)
    history_fix = x.fix[p][None].repeat(n, 1, 1)
    histg = x.g[p][None].repeat(n, 1, 1, 1)
    if s >= t - 8:
        histg[:, s - (t - 8)] = g
        history_fix[:, s - (t - 8)] = fix
    rng = gen(seed)
    obs = (x.p[p][None].float(), histg.float(), x.v[p][None].float())
    noise = tuple(a * 0.875 + 0.125 * torch.randn(a[:1].shape, generator=rng, device=DEV) for a in obs)
    noise = tuple(z.expand(n, *z.shape[1:]) for z in noise)
    with T.autocast(DEV, m.cfg):
        tok, ang = den.embed(noise, (m.belief.memory(bp[:, p]), rec[:, :8].expand(n, -1, -1, -1)), history_fix)
        cond = den.conds(torch.full_like(prev, M.shortcut_code(7, 2, den.k_max)), prev)
        win = den._window(8, torch.zeros_like(prev), torch.ones_like(prev, dtype=torch.bool), DEV)
        phase = den.time_angles(torch.arange(8, device=DEV), x.pos[p][None].expand(n, -1, -1), history_fix)
        cache = den.new_cache()
        cache.update(t=8, kv=[])
        for j, blk in enumerate(den.blocks):
            tok, v = blk(
                tok, cond, phase if blk.temporal else ang, win if blk.temporal else None, None, den.phys
            )
            if blk.temporal:
                cache["kv"].append(tuple(q[:, -4:].contiguous() for q in v))
    return dict(
        cache=cache,
        cmd=x.prev[t].expand(n, 1),
        pos=x.pos[t].expand(n, 1, 2),
        fix=torch.ones(n, 1, 2, dtype=torch.long, device=DEV),
        bp=bp[:, t : t + 1],
        record=rec[:, 8:9].expand(n, -1, -1, -1),
    )


def archive(x, base, s, fix, val, which):
    # Point each branch to its own write. Its timestamp, eligibility and location remain identical.
    f = S.expand(base, len(which))
    at = torch.arange(len(which), device=DEV)
    xx = f.x = copy(x)
    xx.p = torch.cat((x.p, x.p[s : s + 1].expand(len(at), -1, -1)))
    xx.cond = torch.cat((x.cond, x.cond[s : s + 1].expand(len(at), -1)))
    mask = x.look.new_zeros(len(at), 81).scatter_(1, M.window(fix[which]), 1.0)
    xx.look = torch.cat([x.look, mask])
    xx.val = torch.cat([x.val, val[which]])
    f.replaced = f.evt == s
    f.evt = torch.where(f.replaced, x.n + torch.div(f.col, len(R.SLOT), rounding_mode="floor"), f.evt)
    return f


def sharp(m, x, t, q, seed, h, ct, f, n):
    den = m.denoiser
    fix = C.CENTRES.to(DEV)[q].expand(n, 1, 2).contiguous()
    prior = gen(seed)
    batch = (x.p[t].float(), torch.zeros((9, 64), device=DEV), x.v[t].float())
    noise = [
        torch.randn((2, 1, *z.shape), device=DEV, generator=prior).repeat_interleave(n // 2, dim=0)
        for z in batch
    ]
    inp = tuple((0.875 * z + 0.125 * e if k != 1 else e) for k, (e, z) in enumerate(zip(noise, batch)))
    codes = tuple(torch.full_like(ct["cmd"], M.shortcut_code(k, 2, den.k_max)) for k in (7, 0))
    hook = R.Hooks(f, h, fix)
    ctr = m.belief.memory(ct["bp"]), ct["record"]
    value = den.step(inp, codes, ct["cmd"], ctr, fix, ct["cache"], place=hook, pos=ct["pos"])[0][1]
    light = batch[2].expand(n, -1)
    cells = M.window(fix[:, 0])
    target = M.cell_pixels(M.crop(x.rgb[t : t + 1], fix[:1, 0])).expand(n, -1, -1)
    return -M.pixel_nll(*m.pixels(m.tsp.reconstruct(value[:, 0], light, cells), light, cells), target).mean(
        (-1, -2)
    )


def grade(m, x, u, h, read, record, prep, j):
    s, t, c, q = (int(record[k]) for k in ["s", "t", "c", "q"])
    seed = SEED + 10000 * x.world + 100 * j
    k = c if c >= 0 else 31
    cls = int(x.z["packed"][t, k])
    spatial = gpu([0, 1, 2, 3, 4, 5, 1, 0, 1, 0, 6, 7])
    sensory = gpu([0, 1, 2, 3, 4, 5, 0, 1, 6, 7, 8, 9])
    ba = prep.bp[:, j][sensory]
    g, fix, val = prep.g[:, j], prep.fix[:, j], prep.val[:, j]
    base = R.memory(x, [t])
    out = []
    width = max(1, 92000 // max(len(base.evt), 1))
    if width < 12:
        width = 6 if width >= 6 else 2 if width >= 2 else 1
    for ids in torch.arange(12, device=DEV).split(width):
        n = len(ids)
        bn = sensory[ids]
        ct = context(m, x, s, t, g[bn], fix[bn], ba[ids], seed + 11)
        ctx = S.multiply(ct, 2)
        rows = 2 * n
        store = archive(x, base, s, fix, val, spatial[ids].repeat(2))
        noise = tuple(z.repeat_interleave(n, dim=0) for z in R.random_noise(2, seed + 1))
        with T.autocast(DEV, m.cfg):
            h.inputs(store)
            p, v = R.predict(m, ctx, store, h, noise, steps=4)
            # mass per returning slot averaged across four reads of the final sampling step
            mask = store.replaced & (store.slot == int(record["a"]))
            mass = sum((a[0] * mask).reshape(rows, -1).sum(1) for a in store.blend) / 4
            val_ll = sharp(m, x, t, q, seed + 3, h, ctx, store, rows)
            feat = m.outcome.features(ctx["bp"][:, 0], None)
            rew = u.reward[t].expand(rows)
            reward = m.outcome.reward_logp(feat, rew)
            cont = m.outcome.cont_logit(feat, rew).float()
            logp = reward + F.logsigmoid(torch.where(u.done[t], -cont, cont))
        hit = S.probe(p, v, read)[:, k].argmax(-1) == cls
        err = (p - x.p[t].float()).square()
        metrics = [
            err.mean((1, 2)),
            err[:, k].mean(1),
            hit.float(),
            val_ll,
            logp,
            mass,
            reward,
            (ctx["bp"][:, 0] - ba[0, t]).float().square().mean(1).sqrt(),
        ]
        out.append(torch.stack([r.float().reshape(2, n) for r in metrics], -1))
    out = torch.cat(out, 1).cpu().numpy()
    assert np.isfinite(out).all()
    delta = abs(out[:, 0] - out[:, 9]).max()
    assert delta < 2e-5, ("same intervention differs", delta, out[:, [0, 9]])
    if t - s <= 4:
        assert abs(out[:, 0] - out[:, 6]).max() < 2e-5
    if c >= 0:
        assert int((base.evt == s).sum()) > 0
    return out


def data(w, m):
    x = R.device(R.data(w))
    x.model = m
    x.rgb = todev(np.load(RUN / f"rgb{w // 24}.npy", mmap_mode="r")[w % 24, : x.n])
    return x


@torch.no_grad()
def main():
    gpu_check()
    torch.cuda.set_per_process_memory_fraction(0.45)
    start = time.monotonic()
    smoke = "--smoke" in sys.argv
    sites = np.load(ROOT / "sites.npz")["sites"]
    m, h, _, _, _, step = E.models(E.OUT / "final_1800.pt")
    assert not h.with_belief and step == 1800
    read = S.load_reader(S.READER, S.CK, DEV)
    for w in np.unique(sites["w"]):
        path = RUN / f"paired{w}.npy"
        if path.exists() and not smoke:
            continue
        if w % 3 == 0:
            gpu_check()
        x = data(int(w), m)
        u = inputs(x, m)
        trial = sites[sites["w"] == w]
        prep = prepare(m, x, trial, u, smoke or w == 312)
        rows = []
        for j, r in enumerate(trial):
            a = grade(m, x, u, h, read, r, prep, j)
            rows.append(a)
            if smoke:
                print("check", r["tag"], np.round(a[:, 0].mean(0), 6), flush=True)
        if not smoke:
            np.save(path, np.stack(rows))
        print(
            w,
            len(rows),
            round(time.monotonic() - start, 2),
            int(torch.cuda.max_memory_allocated() / 2**20),
            flush=True,
        )
        del x, u, prep
        if smoke:
            break
    if not smoke:
        score = np.concatenate([np.load(RUN / f"paired{w}.npy") for w in np.unique(sites["w"])])
        np.savez_compressed(
            ROOT / "paired.npz",
            sites=sites,
            arms=ARMS,
            score=score,
            metrics=["mse", "local", "hit", "visual", "joint", "mass", "reward", "bp"],
        )


if __name__ == "__main__":
    main()
