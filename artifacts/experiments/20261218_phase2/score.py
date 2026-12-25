"""Paired physical sampling. Readout-only scripts never update a model or commit a generated frame."""

from reader import (
    ROOT,
    RUN,
    SLOT,
    DEV,
    SEEDS,
    T,
    Head,
    torch,
    np,
    data,
    device,
    base,
    memory,
    predict,
    context,
    random_noise,
)
import reader as backend
from cohorts import select
from reference import static
from saccade.eval.s1 import load_reader
from encode import CK
import sys
import time
from concurrent.futures import ThreadPoolExecutor

READER = ROOT.parent / "20261217_learned_place_read/run/s1/results.reader.pt"
N = 4
# Evaluate exactly the same ragged reductions in fixed chronological order, without unordered GPU adds.


def stable_sum(f, v):
    return torch.segment_reduce(v.contiguous(), "sum", lengths=f.count, initial=0.0)


def stable_softmax(f, logit, na):
    z = logit.float()
    blank = na.float()
    peak = torch.maximum(blank, torch.segment_reduce(z, "max", lengths=f.count, initial=-torch.inf))
    u = torch.exp(z - peak[f.col])
    v = torch.exp(blank - peak)
    den = v + stable_sum(f, u)
    return u / den[f.col], v / den


backend.add = stable_sum
backend.softmax = stable_softmax

# Names use forward mixtures. A zero vector is no injected memory.
NORMAL = [
    "refine",
    "parallel",
    "cut",
    "blind",
    "init",
    "off",
    "empty",
    "ridge",
    "mean",
    "latest",
    "clear",
    "pre",
    "post",
    "flip",
    "sham",
    "cold",
    "empty_cold",
    "clear_cold",
]
BIND = [
    "refine",
    "parallel",
    "cut",
    "blind",
    "init",
    "off",
    "empty",
    "exact",
    "other",
    "latest",
    "exchange",
    "sham",
    "erase",
    "cosine",
    "full",
    "two",
    "flat_age",
    "partial",
    "force",
]


def get_nets(seed, check=False):
    path = RUN / f"final{seed}.pt"
    if check and not path.exists():
        path = sorted(RUN.glob(f"chunk_{seed}_at*.pt"), key=lambda p: int(p.stem.split("at")[-1]))[-1]
    ck = torch.load(path, weights_only=not check, map_location=DEV)
    out = {}
    for j, name in enumerate(["refine", "parallel"]):
        net = Head(name).to(DEV)
        net.load_state_dict(ck[name] if "nets" not in ck else ck["nets"][j])
        out[name] = net.eval().requires_grad_(False)
    torch.manual_seed(seed)
    out["init"] = Head("refine").to(DEV).eval().requires_grad_(False)
    return out


def probe(p, v, read):
    features = torch.cat([p[:, :63], v[:, None].expand(-1, 63, -1)], -1)
    return read(features.half())["terr"].float()


def selection(x):
    s = select(x.z, x.d, x.truth, 11032029 + x.world)
    for key in ["pair", "matched"]:
        q = s[key]
        if len(q):
            a, b, c, d = q.T
            assert np.all(x.d["id"][a, b] == x.d["id"][c, d])
            assert (x.z["packed"][a, b] != x.z["packed"][c, d]).all()
            assert (x.allowed[a, b] & x.allowed[c, d]).all()
            if key == "matched":
                assert np.array_equal(x.z["position"][a], x.z["position"][c])
                assert np.array_equal(x.z["prev"][a], x.z["prev"][c])
    return s


def candidates(x, bind):
    s = selection(x)
    result = []
    for tag, rows in s.items():
        if (tag in ("matched", "pair")) != bind:
            continue
        for row in rows:
            if bind:
                t, c, t2, c2 = map(int, row)
                result.append((tag, t, c, t2, c2))
            else:
                result.append((tag, *map(int, row), -1, -1))
    return result


def expand(f, number):
    # Replica-major order on the batch dimension.
    from types import SimpleNamespace

    g = SimpleNamespace(**vars(f))
    if number == 1:
        return g
    g.b *= number
    g.size *= number
    g.t = f.t.repeat(number)
    for key in ("count", "evt", "slot", "scale", "age", "missing", "flat"):
        setattr(g, key, getattr(f, key).repeat(number))
    g.col = (f.col[None, :] + torch.arange(number, device=DEV)[:, None] * f.size).flatten()
    return g


def multiply(ctx, r):
    def rep(x):
        return x.repeat(r, *([1] * (x.ndim - 1)))

    out = {k: rep(v) for k, v in ctx.items() if k != "cache"}
    c = ctx["cache"]
    cache = dict(t=c["t"], kv=[tuple(rep(v) if v is not None else None for v in kv) for kv in c["kv"]])
    return dict(**out, cache=cache)


def randoms(ids, world, n):
    # Pair neighboring sides by using the same seed even if processed in different blocks.
    rows = [random_noise(n, 81119723 + world * 50000 + int(i)) for i in ids]
    return tuple(torch.stack([r[q] for r in rows], 1).flatten(0, 1) for q in [0, 1])


def prespec(x, t, c):
    ctrl = c.copy()
    ctrl[c < 0] = int(SLOT[0])
    k = x.truth
    i = np.searchsorted(SLOT, ctrl)
    start = x.d["a"][t, ctrl]
    amount = x.d["amount"][t, ctrl]
    stage = x.z["life"][t]
    earlier = x.d["src"][(start + amount - 1).clip(min=0)] // 81
    meta = dict(
        t=t,
        c=c,
        cls=x.z["packed"][t, ctrl],
        old=k["old"][t, ctrl],
        boundary=k["boundary"][t, ctrl],
        delay=x.d["gap"][t, ctrl],
        source_n=amount,
        world=np.full(len(t), x.world),
        commanded=x.z["prev"][t],
        reward=x.z["reward"][t],
        end_n=x.total[t, i],
        eps=np.full(len(t), x.z["eps"]),
        slot=i,
        life=stage,
        last_life=x.z["life"][earlier],
        light=x.z["light"][t],
        source_light=x.z["light"][earlier],
        law=np.full(len(t), x.z["var"]),
        high=np.array(
            [
                len(np.unique(x.z["position"][: max(0, j - 4)][x.z["anchor"][: max(0, j - 4)]], axis=0))
                for j in t
            ]
        ),
    )
    for tag in ["same", "across", "passive", "once", "stale", "occluded", "late", "witness"]:
        meta[tag] = k[tag][t, ctrl]
    return meta


def scorepack(x, read, f, meta, target, outputs, labels):
    n = f.b
    grid = torch.tensor(x.z["packed"][f.rows], device=DEV).long()
    mask = torch.tensor(x.truth["clear"][f.rows, :63], device=DEV)
    fc = target
    actual = probe(x.p[f.t], x.v[f.t], read).argmax(-1)
    lens = torch.arange(n, device=DEV)
    obs = dict(probe=actual[lens, fc], den=mask.sum(1), actual_all=((actual == grid) & mask).sum(1))
    for name in ["all", "unseen", "archived", "stable", "changed"]:
        keep = mask.clone()
        if name == "all":
            keep[lens, fc] &= torch.tensor(meta["c"] < 0, device=DEV)
        if name == "unseen":
            keep &= torch.tensor(x.truth["never"][f.rows, :63], device=DEV)
        if name == "archived":
            keep &= torch.tensor(x.allowed[f.rows, :63], device=DEV)
        if name == "stable":
            keep &= torch.tensor(x.allowed[f.rows, :63] & x.truth["stable"][f.rows, :63], device=DEV)
        if name == "changed":
            keep &= torch.tensor(x.allowed[f.rows, :63] & x.truth["witness"][f.rows, :63], device=DEV)
        obs["den_" + name] = keep.sum(1)
        obs["hits_" + name] = torch.stack(
            [((outputs[k][0] == grid[None, :, :]) & keep[None]).sum(-1) for k in labels], 1
        ).transpose(0, 2)
    for which, index in [
        ("hard", 0),
        ("mse", 1),
        ("prob", 2),
        ("null", 3),
        ("mass", 4),
        ("top", 5),
        ("allmse", 6),
    ]:
        obs[which] = torch.stack([outputs[k][index] for k in labels], 1)
        if index == 0:
            obs[which] = (
                obs[which]
                .gather(3, fc[None, None, :, None].expand(len(obs[which]), len(labels), -1, 1))
                .squeeze(-1)
            )
        obs[which] = obs[which].transpose(0, 2)
    return {**meta, **{k: v.detach().cpu().numpy() for k, v in obs.items()}}


def contrast(f, meta, bind):
    """Evaluation-only manipulations at one location, all else unchanged."""
    n = f.b
    j = meta["slot"]
    cols = torch.tensor(np.arange(n) * len(SLOT) + j, device=DEV)
    owner = f.col // len(SLOT)
    focus = f.col == cols[owner]
    boundary = torch.tensor(meta["boundary"], device=DEV)
    usable = boundary[owner] >= 0
    older = f.evt < boundary[owner]
    counts = f.count.view(n, len(SLOT))
    area = counts.gather(1, torch.tensor(j, device=DEV)[:, None])
    diff = (counts - area).abs()
    diff[torch.arange(n, device=DEV), torch.tensor(j, device=DEV)] = 10**9
    neighbor = diff.argmin(1)
    sham = f.col == (neighbor[owner] + owner * len(SLOT))
    left = f.count.cumsum(0) - f.count
    idx = torch.arange(len(f.evt), device=DEV)
    other = left[f.col] + f.count[f.col] - 1 - (idx - left[f.col])

    def perm(sel):
        pos = torch.where(sel, other, idx)
        return f.evt[pos], f.slot[pos]

    aux = dict(
        focus=focus,
        owner=owner,
        old=older & usable & focus,
        new=~older & usable & focus,
        flip=perm(focus),
        sham=perm(sham),
        cols=cols,
    )
    if bind:
        h = f.t[owner]
        that = f.t[(owner ^ 1)]
        relevant = focus & ((f.evt == h) | (f.evt == that))
        assert int(relevant.sum()) == n * 2
        alt = torch.where(f.evt == h, that, h)
        aux["swap"] = torch.where(relevant, alt, f.evt)
        aux["others"] = focus & ~relevant
        aux["erase"] = focus & (f.evt == h)
        # Exchange two unrelated event cues on the same query location.
        free = focus & ~relevant
        allowed = idx.masked_fill(~free, -1)
        first = allowed.new_full((f.size,), -1).scatter_reduce_(0, f.col, allowed, "amax")
        second = (
            first.clone()
            .fill_(-1)
            .scatter_reduce_(0, f.col, allowed.masked_fill(idx == first[f.col], -1), "amax")
        )
        row1 = first[f.col]
        row2 = second[f.col]
        idx2 = torch.where((idx == row1) & (row2 >= 0), row2, torch.where(idx == row2, row1, idx))
        aux["other_swap"] = f.evt[idx2]
    return aux


def cue_switch(h, f, alt):
    # Switch only the transition pointers in the query-address term. Raw evidence, value and age untouched.
    z = f.x
    cc = torch.nn.functional.normalize(
        h.content(z.exposed.float()).float() + h.act(z.prev + 1).float(), dim=-1
    )
    same = cc[f.t] @ cc.T
    f.match = same[f.col // len(SLOT), alt] * h.strength.clamp(max=3.8).exp()


def controls(f, aux, bind, names):
    x = f.x
    out = {}
    for k in names:
        if k in ["empty", "latest", "mean", "ridge", "clear"]:
            out[k] = static(f, k)
    if bind:
        cold = out["empty"]
        fixed = cold.clone()
        contrary = cold.clone()
        for i in range(f.b):
            idx = aux["cols"][i]
            fixed[idx] = x.val[f.t[i], f.x.slots[idx % len(SLOT)]]
            jj = f.col == idx
            contrary[idx] = x.val[f.t[i ^ 1], f.slot[jj & (f.evt == f.t[i ^ 1])][0]]
        out["full"] = x.val[f.t][:, x.slots].reshape(f.size, 4, 16).float()
        out["exact"] = fixed
        out["other"] = contrary
        # Nearest antecedent under raw periphery cosine. Never use a time or identity hint.
        r = torch.nn.functional.normalize(x.exposed.float(), dim=1)
        sim = (r[f.t] @ r.T)[aux["owner"], f.evt]
        best = torch.full((f.size,), -torch.inf, device=DEV).scatter_reduce_(0, f.col, sim, "amax")
        sel = torch.arange(len(sim), device=DEV)
        last = torch.full((f.size,), -1, device=DEV, dtype=torch.long).scatter_reduce_(
            0, f.col, sel.masked_fill(sim < best[f.col], -1), "amax"
        )
        out["cosine"] = (
            x.val[f.evt[last.clip(min=0)], f.slot[last.clip(min=0)]]
            .float()
            .masked_fill(f.missing[:, None, None], 0)
        )
    return out


def pack(model, read, nets, x, rows, bind, seedn, small=False):
    names = BIND if bind else NORMAL
    t = np.array([j[1] for j in rows])
    c = np.array([j[2] for j in rows])
    ids = np.where(c >= 0, c, int(SLOT[0]))
    meta = prespec(x, t, c)
    meta["tag"] = np.array([z[0] for z in rows])
    meta["pair"] = np.array([z[3] for z in rows])
    focus = torch.tensor(ids, device=DEV)
    f = memory(x, t, replay=bind)
    aux = contrast(f, meta, bind)
    overrides = controls(f, aux, bind, names)
    cold = context(model, x, f.t, False, 0)
    ctx = cold if bind else context(model, x, f.t, True, 1120000 + x.world * 50 + seedn)
    draws = 2 if small else N
    width = 2 if len(f.evt) > 405000 else draws
    width = min(width, draws)
    ids0 = meta["pair"] if bind else t
    noise = randoms(ids0, x.world, draws)
    output = {}
    for offset in range(0, draws, width):
        n = min(width, draws - offset)
        regular = multiply(ctx, n)
        empty = multiply(cold, n)
        new = expand(f, n)
        sel = torch.arange(new.b, device=DEV)
        q = focus.repeat(n)
        slot = aux["cols"].repeat(n) + f.size * (sel // len(t))
        eps = tuple(y[offset * len(t) : (offset + n) * len(t)] for y in noise)
        for key in names:
            store = overrides.get("empty" if key == "empty_cold" else "clear" if key == "clear_cold" else key)
            static_arm = store is not None
            arm = key if key in {"parallel", "init"} else "refine"
            choices = [None] if static_arm else nets[arm]
            for j, h in enumerate(choices):
                name = key + str(j) if h is not None else key
                if hasattr(new, "deny"):
                    del new.deny
                with T.autocast(DEV, model.cfg):
                    if h is not None:
                        transfer = (
                            tuple(u.repeat(n) for u in aux[key])
                            if not bind and key in ["flip", "sham"]
                            else None
                        )
                        if key == "flat_age":
                            actual = new.age
                            av = stable_sum(new, new.age.log()) / new.count.clamp(min=1)
                            new.age = torch.where(aux["focus"].repeat(n), av[new.col].exp(), actual)
                        h.inputs(new, history=transfer, off=key == "off")
                        if key == "flat_age":
                            new.age = actual
                        if key == "two":
                            new.deny = aux["others"].repeat(n)
                        if key == "force":
                            # Present the real held-out record at the target, in the normal visual context.
                            new.deny = aux["focus"].repeat(n) & ~aux["erase"].repeat(n)
                            new.match[aux["erase"].repeat(n)] = 1000
                        if key == "partial":
                            # Drop a checkerboard of periphery tokens on the query side only.
                            raw = x.exposed.float()
                            cue = raw[new.t].clone().view(new.b, 81, 16)
                            cue[:, 1::2] = 0.0

                            def fn(raw, prev):
                                return torch.nn.functional.normalize(
                                    h.content(raw).float() + h.act(prev + 1).float(), dim=-1
                                )

                            table = fn(raw, x.prev)
                            sim = fn(cue.flatten(1), x.prev[new.t]) @ table.T
                            new.match = sim[new.col // len(SLOT), new.evt] * h.strength.clamp(max=3.8).exp()
                        if bind and key in ["exchange", "sham"]:
                            cue_switch(h, new, aux["swap" if key == "exchange" else "other_swap"].repeat(n))
                        if bind and key == "erase":
                            new.deny = aux["erase"].repeat(n)
                        if key == "pre":
                            new.deny = aux["new"].repeat(n)
                        if key == "post":
                            new.deny = aux["old"].repeat(n)
                    p, v = predict(
                        model,
                        empty if key.endswith("cold") else regular,
                        new,
                        h,
                        eps,
                        store.repeat(n, 1, 1) if static_arm else None,
                        4,
                        cut=key == "cut",
                        blind=key == "blind",
                    )
                assert torch.isfinite(p).all()
                res = probe(p, v, read)
                hard = res.argmax(-1)
                conf = res.softmax(-1)[
                    sel, q, torch.tensor(meta["cls"], device=DEV).long().repeat(n).clip(0, 16)
                ]
                loss = (p[sel, q] - x.p[new.t, q].float()).square().mean(-1)
                mm = (p - x.p[new.t].float()).square().mean((1, 2))
                null = loss.new_zeros(new.b)
                mass = null.clone()
                top = null.clone()
                if h is not None:
                    for w, na in new.blend:
                        null += na[slot] / 4
                        ok = (
                            (new.evt == new.t[new.col // len(SLOT)])
                            if bind
                            else (
                                new.evt
                                >= torch.tensor(meta["boundary"], device=DEV).repeat(n)[new.col // len(SLOT)]
                            )
                        )
                        mass += stable_sum(new, w * ok)[slot] / 4
                        if bind:
                            peak = w.new_zeros(new.size).scatter_reduce_(0, new.col, w, "amax")
                            top += (stable_sum(new, w * ok * (w == peak[new.col]))[slot] > 0).float() / 4
                score = [hard, loss, conf, null, mass, top, mm]
                if name not in output:
                    output[name] = [[] for _ in score]
                for i, value in enumerate(score):
                    output[name][i].append(value.view(n, len(t), *value.shape[1:]))
    final = {k: [torch.cat(g) for g in values] for k, values in output.items()}
    keys = list(final)
    return scorepack(x, read, f, meta, focus, final, keys), keys


def parts(x, rows, bind, budget=405000, limit=20):
    ret = []
    total = 0
    for j, (tag, t, c, u, k) in enumerate(rows):
        group = [(tag, t, c, u, k)] if not bind else [(tag, t, c, 2 * j, 0), (tag, u, k, 2 * j, 1)]
        size = int(sum(x.total[r[1]].sum() if bind else x.d["amount"][r[1]].sum() for r in group))
        if ret and ((len(group) + len(ret)) > limit or total + size > budget):
            yield ret
            ret = []
            total = 0
        ret.extend(group)
        total += size
    if ret:
        yield ret


@torch.no_grad()
def run(smoke):
    m = base()
    read = load_reader(READER, CK, DEV)
    nets = dict(refine=[], parallel=[], init=[])
    for seed in SEEDS[:1] if smoke else SEEDS:
        for k, v in get_nets(seed, smoke).items():
            nets[k].append(v)
    tic = time.monotonic()
    validating = "--validate" in sys.argv
    todo = [96, 117] if (smoke or validating) else list(range(120, 216))
    todo = [w for w in todo if validating or smoke or not (RUN / f"test_{w}.npz").exists()]
    if not todo:
        return
    with ThreadPoolExecutor(1) as pool:
        nxt = pool.submit(data, todo[0])
        for j, w in enumerate(todo):
            x = nxt.result()
            if j + 1 < len(todo):
                nxt = pool.submit(data, todo[j + 1])
            device(x)
            x.model = m
            bundle = {}
            for bind in [False, True]:
                rows = candidates(x, bind)
                if not rows:
                    continue
                if smoke:
                    rows = rows[: (2 if bind else 5)]
                allz = []
                for l0, part in enumerate(parts(x, rows, bind)):
                    record, arms = pack(m, read, nets, x, part, bind, l0, small=smoke)
                    if smoke and not l0:
                        rep, _ = pack(m, read, nets, x, part, bind, l0, small=True)
                        print(
                            "repeat probe",
                            w,
                            bind,
                            arms,
                            (rep["hard"] != record["hard"]).sum((0, 2)),
                            np.max(abs(rep["mse"] - record["mse"]), axis=(0, 2)),
                            flush=True,
                        )
                        assert np.array_equal(rep["hard"], record["hard"]) and np.array_equal(
                            rep["mse"], record["mse"]
                        ), "repeat changed"
                        print(
                            "repeat",
                            w,
                            bind,
                            np.max(abs(rep["mse"] - record["mse"])),
                            record["hard"].shape,
                            flush=True,
                        )
                    allz.append(record)
                group = "b" if bind else "p"
                bundle[group + "_arms"] = np.array(arms)
                for k in allz[0]:
                    bundle[group + "_" + k] = np.concatenate([a[k] for a in allz])
            bundle["seconds"] = round(time.monotonic() - tic, 3)
            print(
                w,
                len(bundle["p_t"]),
                len(bundle.get("b_t", [])),
                bundle["seconds"],
                int(torch.cuda.max_memory_allocated() / 2**20),
                flush=True,
            )
            path = RUN / f"{'probe' if smoke else 'val' if validating else 'test'}_{w}.npz"
            tmp = path.with_suffix(".part.npz")
            np.savez_compressed(tmp, **bundle)
            tmp.replace(path)
            del x


if __name__ == "__main__":
    run("--smoke" in sys.argv)
