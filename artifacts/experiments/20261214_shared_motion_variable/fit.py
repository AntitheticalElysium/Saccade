"""Factual and paired hidden-layer fits from real TRAIN fragments with native AP1 contexts."""

import argparse, time
from contextlib import ExitStack
from unittest.mock import patch
import numpy as np
import torch
from saccade import data as D
from .core import live, OUT, M, T, World, ViewAdapter, dump, path_for


@torch.no_grad()
def contexts(w, episodes, starts, length, seed):
    cfg, m, den = w.cfg, w.m, w.den
    n = len(episodes)
    c = live.gather(w, episodes, starts, length, seed)
    assert c["valid"].all() and not c["first"][:, 1:].any()
    c["first"][:, 0] = True
    pos = c["position"]
    fix = c["fixation"]
    a = c["prev_action"]
    gen = torch.Generator(device="cuda").manual_seed(seed + 19)
    store = {}

    def capture(i, fn):
        def project(*args, **kwargs):
            q, k, v = fn(*args, **kwargs)
            store["k" + str(i)] = k.contiguous()
            store["v" + str(i)] = v.contiguous()
            return q, k, v

        return project

    with T.autocast(w.device, cfg), ExitStack() as stack:
        obs = m.perception(c["frames"], fix)
        before, after = m.record.scan(m.record.input(obs.p), c["first"], m.record.zero(n, w.device))
        y, _ = m.belief(
            m.belief.tokens(m.belief.percept_embed(obs, after), c["reward"], c["terminated"], c["action"]),
            m.belief.initial(n, w.device),
        )
        y = y[:, 1::2]
        bpred = torch.cat((torch.zeros_like(y[:, :1]), y[:, :-1]), 1)
        memory = m.belief.memory(bpred)
        bank = den.place
        pad = lambda v: torch.cat([v[:, :1].expand(-1, 8, *v.shape[2:]), v], 1)
        valid = pad(c["valid"])
        valid[:, :8] = False
        run = bank.run(
            bank.empty(n, 8, w.device), pad(pos), pad(c["ts"]), pad(fix), pad(c["episode"]), valid, 8
        )
        for i, b in enumerate(layer for layer in den.blocks if layer.temporal):
            stack.enter_context(patch.object(b.attn, "project", capture(i, b.attn.project)))
        M.place_context(
            den,
            tuple(map(pad, obs.parts())),
            pad(a),
            (pad(memory), pad(before)),
            pad(fix),
            pad(c["episode"]),
            valid,
            run,
            cfg,
            gen,
        )
        store.update({f"r{i}": v for i, v in run.reads.items()})
        store = {k: x[:, 8:] for k, x in store.items()}
        store.update(p=obs.p, v=obs.v, fix=fix, a=a, pos=pos, m=memory, rec=den.record_read(before))
    return store


def dataset(w, groups, L):
    eps = [e for e in D.load_split(w.cfg)["train"] if e.T >= L]
    rng = np.random.default_rng(682315)
    selected = rng.choice(len(eps), groups * 8, replace=False)
    data = [eps[j] for j in selected]
    starts = [int(rng.integers(e.T - L + 2)) for e in data]
    buf = {}
    for i in range(0, len(data), 8):
        block = contexts(w, data[i : i + 8], starts[i : i + 8], L, 11301 + i)
        if not buf:
            buf = {k: x.new_empty((len(data), *x.shape[1:])) for k, x in block.items()}
        for k, x in block.items():
            buf[k][i : i + 8] = x
    return buf, [(e.key, t) for e, t in zip(data, starts)]


def training_step(w, model, buf, j, arm, variant, size, gen):
    den = w.den
    dev = w.device
    n = len(buf["p"])
    indices = torch.randint(n, (size,), device=dev, generator=gen)

    def pick(k):
        return buf[k][indices, j : j + 1]

    def hist(k):
        return buf[k][indices, j - den.window : j]

    pos = pick("pos")
    prev = buf["p"][indices, j - 1 : j].float()
    step = pos - buf["pos"][indices, j - 1 : j]
    # Empirical marginal of sensed displacements, independent of the scene/command.
    alt = step[torch.randperm(size, device=dev, generator=gen)]
    mask = (alt != step).any(-1)
    loc = den.place.location
    cells = loc.world.nonzero().flatten()
    # Exact same frozen calibration and null comparison as the memory, used here for labels only.
    with torch.no_grad(), torch.autocast("cuda", enabled=False):
        shift = loc.phase(alt - step)
        sim = (loc.sightings(shift) @ loc.sightings(shift.new_zeros(1, shift.shape[-1]))[0].T) / len(loc.W)
        value, index = sim.max(-1)
        ok = (value > den.place.null) & mask[..., None]
        real = pick("p").float()
        other = real.clone()
        other[:, :, cells] = real.gather(2, cells[index][..., None].expand(-1, -1, -1, real.shape[-1]))
        valid = torch.zeros_like(real[..., 0], dtype=torch.bool)
        valid[:, :, cells] = ok
        other = torch.where(valid[..., None], other, real)
    paired = variant != "factual"
    dup = lambda x: torch.cat([x, x], 0)
    views = torch.cat((step, alt if paired else step), 0)
    target = torch.cat((real, other if paired else real), 0)
    # Paired scenes share history, action, store evidence, noise and level. No clean target at signal zero.
    u = torch.randint(0, 4, step.shape[:2], device=dev, generator=gen)
    u[::2] = 0
    s = dup(u)
    tau = s.float() / 4

    def noise(x, t):
        return t * x + (1 - t) * dup(torch.randn(x[:size].shape, device=dev, generator=gen))

    p = noise(target, tau[..., None, None])
    v = noise(dup(pick("v").float()), tau[..., None])
    g = p.new_zeros((size * 2, 1, M.G, den.inp[1].in_features))
    code = M.shortcut_code(s * 2, 2, den.k_max)
    memory = dup(pick("m")), dup(pick("rec"))
    fix = dup(pick("fix"))
    kv = [tuple(dup(hist(f"{a}{i}")) for a in ("k", "v")) for i in (0, 1)]
    place = M.PlaceReads(den.place, {i: dup(pick(f"r{i}")) for i in range(len(den.place.stores))})
    place.pos = dup(pos - step) + views
    model.input(views, dup(prev), dup(pick("a")))
    with patch.object(den.record_read, "forward", lambda x: x):
        output = den.step((p, g, v), code, dup(pick("a")), memory, fix, dict(t=j, kv=kv), place=place)[0][0]
    model.context = None
    error = (output.float() - target).square().mean(-1)
    fact = error[:size].mean()
    second = (error[size:] * valid).sum() / valid.sum().clamp_min(1) if paired else error[size:].mean()
    objective = (fact + second) / 2
    if variant == "light":
        objective = (4 * fact + second) / 5
    if variant in ("anchor", "contrast"):
        matched = M.PlaceReads(den.place, {k: v[:size] for k, v in place.reads.items()})
        matched.pos = pos
        with torch.no_grad(), patch.object(den.record_read, "forward", lambda x: x):
            ref = den.step(
                (p[:size], g[:size], v[:size]),
                code[:size],
                pick("a"),
                tuple(x[:size] for x in memory),
                fix[:size],
                dict(t=j, kv=[tuple(x[:size] for x in pair) for pair in kv]),
                place=matched,
            )[0][0]
        protect = (output[:size].float() - ref.float()).square().mean()
        objective = (fact + second + 4 * protect) / 6
    return objective, torch.stack((fact, second, valid.sum() / mask.sum().clamp_min(1))).detach()


def main(seed, arm, variants, updates=960, groups=22, size=32):
    torch.set_num_threads(2)
    w = World(seed, arm)
    tick = time.monotonic()
    L = 40
    buf, meta = dataset(w, groups, L)
    torch.cuda.synchronize()
    secs = time.monotonic() - tick
    print("context", len(meta), secs, torch.cuda.memory_allocated() / 2**30, flush=True)
    dump(OUT / f"context_{seed}_{arm}.json", dict(samples=meta, length=L, seconds=secs))
    for variant in variants:
        path = path_for(seed, arm, variant)
        if path.exists():
            continue
        torch.manual_seed(73571)
        gen = torch.Generator(device=w.device).manual_seed(73572)
        model = ViewAdapter(w.den, variant).cuda()
        if variant == "contrast":
            observed = buf["pos"][:, 8:] - buf["pos"][:, 7:-1]
            command = buf["a"][:, 8:]
            for cmd in command.unique():
                model.mean_move[cmd] = observed[command == cmd].float().mean(0)
            print("empirical mean", model.mean_move.tolist(), flush=True)
        hook = w.den.blocks[5].register_forward_hook(model.apply_hidden)
        opt = torch.optim.AdamW(model.parameters(), lr=1.6e-3, weight_decay=0.002)
        cost = []
        trace = []
        start = time.monotonic()
        rng = np.random.default_rng(38291)
        for i in range(updates):
            opt.zero_grad(set_to_none=True)
            j = int(rng.integers(w.den.window, L))
            with T.autocast(w.device, w.cfg):
                loss, fields = training_step(w, model, buf, j, arm, variant, size, gen)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            cost.append(fields)
            if (i + 1) % 80 == 0 or i == updates - 1:
                row = [
                    i + 1,
                    *torch.stack(cost).mean(0).cpu().tolist(),
                    float(model.temp.exp()),
                    time.monotonic() - start,
                ]
                print(arm, seed, variant, row, flush=True)
                cost = []
                trace.append(row)
        hook.remove()
        T.atomic_checkpoint(model.state_dict(), path)
        dump(
            path.with_suffix(".json"),
            dict(
                updates=updates,
                arm=arm,
                seed=seed,
                variant=variant,
                params=sum(p.numel() for p in model.parameters()),
                trace=trace,
                peak_GiB=torch.cuda.max_memory_allocated() / 2**30,
            ),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("seed", type=int)
    p.add_argument("arm")
    p.add_argument("variants", nargs="+")
    p.add_argument("--updates", type=int, default=960)
    p.add_argument("--groups", type=int, default=22)
    p.add_argument("--size", type=int, default=32)
    main(**vars(p.parse_args()))
