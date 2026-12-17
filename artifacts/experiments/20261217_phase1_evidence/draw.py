"""Paired one-step physical sampler. Single-slot edits after the real stream's read. No history receives a simulated observation."""

import sys
import time
from .common import torch, np, info, M, T, EV, RR, K, DEV, RUN, setup, space, reader, save, npz
from .capture import state, restore
from .separate import CONDITIONS

MAIN = [
    "F",
    "A",
    "B",
    "AB",
    "table",
    "table_A",
    "table_B",
    "table_AB",
    "clear",
    "latest_pose",
    "latest_table",
    "latest",
    "last_raw",
    "stale",
    "neutral",
    "fresh_ridge",
    "old_ridge",
    "strongest",
    "whole_empty",
    "zero_record",
    "no_recent",
    "clear_no_recent",
    "clear_no_record",
    "remove_record_and_recent",
    "repeat",
]
STABLE = ["F", "A", "B", "AB", "table", "table_AB", "clear", "latest_pose", "latest", "stale", "neutral"]
WIDTH = (K + 1) * 4


def expand(x, b):
    return x.expand(b, *x.shape[1:]).contiguous()


def draw(m, d, ctx, x, p, v, zero, make_first=True):
    den = m.denoiser
    cfg = m.cfg
    b = len(p)
    reset = zero[:, None, None, None]
    mem = m.belief.memory(expand(ctx["bp"], b)), torch.where(reset, 0.0, ctx["rec"])
    command = expand(ctx["cmd"], b)
    pos = expand(ctx["pos"], b)
    fix = torch.ones((b, 1, 2), device=DEV, dtype=torch.long)
    g = torch.zeros(b, 1, M.G, den.inp[1].in_features, device=DEV)
    ladd, level, dt = M.shortcut_ladder(cfg)
    limit = cfg["perception"]["periphery"]["tanh_clamp"]
    reads = M.PlaceReads(
        den.place, {s: den.place.tokens(val.flatten(-2)[:, None], fix) for s, val in enumerate(x.unbind(1))}
    )
    result = []
    for j, (k, tau) in enumerate(ladd):
        code = torch.full((b, 1), M.shortcut_code(k, level, den.k_max), device=DEV)
        y = den.step((p, g, v), code, command, mem, fix, d, place=reads, pos=pos)[0]
        pred = y[0].float().clamp(-limit, limit)
        lum = y[2].float().clamp(-limit, limit)
        if j == 0 and make_first:
            result.append((pred[:, 0], lum[:, 0]))
        p = p + (pred - p) / (1 - tau) * dt
        v = v + (lum - v) / (1 - tau) * dt
    result.append((p[:, 0], v[:, 0]))
    return result


def context(s, m):
    def dev(x):
        return x.to(DEV)[None]

    d = dict(t=s["t"], kv=[tuple(dev(x) for x in row) for row in s["cache"]["kv"]])
    ctx = dict(den=m.denoiser, bp=dev(s["bp"]), cmd=dev(s["cmd"]), pos=dev(s["pos"]), rec=dev(s["rec"]))
    ctx["belief"] = m.belief.memory(ctx["bp"])
    blank = RR.initial_bank(
        m,
        ctx["pos"],
        torch.full_like(ctx["cmd"], s["t"]),
        torch.ones_like(ctx["cmd"]),
        torch.ones_like(ctx["pos"]),
    )
    ctx["empty"] = torch.stack([u[0, 0].view(82, 16) for u in blank.values])
    return d, ctx


def noise(s):
    # Explicit CUDA noise tensors. The supplemental draw has the row coordinates of the original S1 batch.
    b, i = s["n"], s["index"]
    pair = []
    for count, seed in [(K, 73278247 + s["e"] * 3000 + s["t"]), (b, s["seed"])]:
        gen = EV.generator(DEV, seed)
        p = torch.randn(count, 1, 81, 16, device=DEV, generator=gen)
        v = torch.randn(count, 1, 8, device=DEV, generator=gen)
        pair.append((p, v))
    return [torch.cat([u, w[i : i + 1]], 0) for u, w in zip(*pair)], pair[-1]


def repeat_cache(d, b):
    return dict(t=d["t"], kv=[tuple(expand(u, b) for u in x) for x in d["kv"]])


def test_sampler(m, ev, c, ctx, s, original):
    b = s["n"]
    ix = s["index"]
    d = repeat_cache(c, b)
    f = torch.ones(b, 1, 2, device=DEV, dtype=torch.long)
    v = expand(s["read"][None].to(DEV), b)
    bank = M.PlaceStream(m.denoiser.place, b, DEV)
    bank.frame = (expand(ctx["pos"], b), torch.full_like(f[:, :, 0], s["t"]), torch.ones_like(f[:, :, 0]))
    bank.values = [z.flatten(-2)[:, None] for z in v.unbind(1)]
    out = RR.draw(
        ev, m, d, bank, expand(ctx["cmd"], b), expand(ctx["bp"], b), expand(ctx["rec"], b), s["seed"]
    )
    p, light = draw(m, d, ctx, v, *original, torch.zeros(b, dtype=torch.bool, device=DEV))[-1]
    torch.testing.assert_close(out["p"], p, atol=0.0001, rtol=0.0001)
    torch.testing.assert_close(out["v"], light, atol=0.0001, rtol=0.0001)
    return float((p[ix].cpu() - s["pred"]).abs().max())


def run_set(m, c, ctx, s, q, tag, site_no, variants, group, empty, rand):
    # Make fresh seeds independent of arm count. The current record may be clamped but past history is always factual.
    b = K + 1
    read = s["read"].numpy()
    x = np.stack([read] * len(variants))
    for j, k in enumerate(variants):
        if k == "whole_empty":
            x[j] = empty
        elif k == "neutral":
            x[j, :, site_no] = empty[:, site_no]
        elif k in CONDITIONS:
            x[j, :, site_no] = q[k][tag]
        elif k.startswith("clear_"):
            x[j, :, site_no] = q["clear"][tag]
        else:
            assert k in ["repeat", "zero_record", "no_recent", "remove_record_and_recent"], k
    assert len({k in ("no_recent", "clear_no_recent", "remove_record_and_recent") for k in variants}) == 1
    omit = variants[0] in ["no_recent", "clear_no_recent", "remove_record_and_recent"]
    x = torch.tensor(x, device=DEV)
    zs = torch.tensor(
        [k in ("zero_record", "clear_no_record", "remove_record_and_recent") for k in variants], device=DEV
    )
    outputs = []
    for ii in torch.arange(len(variants) * b, device=DEV).split(WIDTH):
        count = len(ii)
        if count < WIDTH:
            ii = torch.cat([ii, ii[:1].expand(WIDTH - count)])
        sel, trial = ii // b, ii % b
        d = m.denoiser.new_cache() if omit else repeat_cache(c, len(ii))
        if omit:
            d["t"] = c["t"]
        y = draw(m, d, ctx, x[sel], rand[0][trial], rand[1][trial], zs[sel])
        p = torch.stack([z[0] for z in y], 1)
        light = torch.stack([z[1] for z in y], 1)
        area = p[:, 1]
        # Exact returned targets, all-cell probe and NLL are evaluated outside autocast.
        with torch.autocast("cuda", enabled=False):
            hit = group["probe"](
                torch.cat([area[:, :63].half(), light[:, 1, None].expand(-1, 63, -1).half()], -1)
            )["terr"]
            other = (hit.argmax(2) == group["truth"][q["j"][tag]]) & group["mask"][q["j"][tag]]
            other[:, site_no] = False
            score = torch.cat(
                [p[:, :, site_no].flatten(1), light.flatten(1), other.sum(1, keepdims=True).float()], 1
            )
        outputs.append(score[:count])
    return torch.cat(outputs, 0).reshape(len(variants), b, -1)


def one(m, ev, s, q, tag, group, test):
    c, ctx = context(s, m)
    h = int(q["slot"][tag])
    isctrl = q["ctrl"][tag] == 1
    names = STABLE if isctrl else MAIN
    rand, orig = noise(s)
    if test:
        info("full vs physical; saved RNG", s["i"], test_sampler(m, ev, c, ctx, s, orig))
    cacheless = [k for k in names if k in ["no_recent", "clear_no_recent", "remove_record_and_recent"]]
    out = {}
    for part in [[k for k in names if k not in cacheless], cacheless]:
        if part:
            scores = run_set(m, c, ctx, s, q, tag, h, part, group, ctx["empty"].cpu().numpy(), rand)
            out.update(dict(zip(part, scores.unbind(0))))
    if test:
        trial = run_set(
            m, c, ctx, s, q, tag, h, ["F", "stale", "latest"], group, ctx["empty"].cpu().numpy(), rand
        )
        info(
            "matched subset",
            float((trial - torch.stack([out[k] for k in ("F", "stale", "latest")])).abs().max()),
        )
    return torch.stack([out[n] for n in names]).cpu().numpy()


@torch.no_grad()
def run(test):
    m, ev = setup()
    torch.cuda.set_per_process_memory_fraction(0.34)
    meta = npz("panel")
    group = dict(
        probe=reader(DEV),
        truth=torch.tensor(meta["truth"].astype(int), device=DEV),
        mask=torch.tensor(meta["masks"], device=DEV),
    )
    start = time.monotonic()
    groups = sorted(set(meta["rows"][:, 5]), reverse=True)
    if test:
        groups = [g for g in groups if (RUN / f"patch_{g:02}.npz").exists()][:4]
    for g in groups:
        dest = f"draw_{g:02}"
        if not test and (RUN / (dest + ".npz")).exists():
            continue
        while not (RUN / f"patch_{g:02}.npz").exists():
            if "--wait" not in sys.argv:
                return
            time.sleep(8)
        z = npz(f"patch_{g:02}")
        which = {}
        tic = time.monotonic()
        space()
        for tag, i in enumerate(z["i"]):
            s = restore(state(i))
            assert s["t"] == z["t"][tag]
            with T.autocast(DEV, m.cfg):
                v = one(m, ev, s, z, tag, group, test)
            which.setdefault(str(z["ctrl"][tag]), []).append(v)
        arr = {k: np.stack(v) for k, v in which.items()}
        core = arr["0"]
        identical = abs(core[:, 0] - core[:, -1])
        assert np.isfinite(core).all()
        info(
            g,
            len(core),
            "repeat",
            identical.max(),
            np.mean(identical != 0),
            "sec",
            round(time.monotonic() - tic, 2),
            round(time.monotonic() - start, 2),
            round(torch.cuda.max_memory_allocated() / 2**30, 2),
        )
        if not test:
            save(dest, **{"z" + k: v for k, v in arr.items()})


if __name__ == "__main__":
    run("--test" in sys.argv)
