"""Matched sensitivity of physical predictions at the onset of dynamic losses. Separate from acquisition."""

import sys
from copy import deepcopy
from .base import C, OUT, np, torch, output, save
from .monitor import check_card


def panel():
    old = np.load(OUT / "one.npz")
    z = np.load(OUT / "matched.npz")
    rng = np.random.default_rng(661817)
    groups = []
    seen = set()
    for typ in [4, 3, 2, 1, 0]:
        flag = old["t"] >= 32
        if typ:
            prev = old["old"] == typ
            evidence = z["old"] == typ
            ix = prev.argmax(1)
            projected = C.Q.OFF[ix] - old["delta"]
            flag &= (
                (prev.sum(1) == 1)
                & (evidence.sum(1) == 1)
                & (prev & evidence).any(1)
                & (np.abs(projected) <= [2, 3]).all(1)
            )
        selected = []
        for i in rng.permutation(np.flatnonzero(flag)):
            key = (old["ep"][i], old["t"][i])
            if key in seen:
                continue
            seen.add(key)
            selected.append((i, typ))
            if len(selected) == 160:
                break
        assert len(selected) == 160
        groups.extend(selected)
    return np.array(groups)


def phys(m, mem, command, pose, fix, cache, bank, seed, steps, test=False):
    den = m.denoiser
    cfg = deepcopy(m.cfg)
    cfg["edm"]["sampler"]["steps"] = steps
    n = len(command)
    dev = pose.device
    gen = torch.Generator(device=dev).manual_seed(seed)
    ladder, e, d = C.M.shortcut_ladder(cfg)
    x = torch.randn(n, 1, 81, 16, device=dev, generator=gen)
    v = torch.randn(n, 1, 8, device=dev, generator=gen)
    g = x.new_zeros((n, 1, 9, 64))
    for s, tau in ladder:
        code = torch.full((n, 1), C.M.shortcut_code(s, e, den.k_max), device=dev)
        pred, _ = den.step((x, g, v), code, command, mem, fix, cache, place=bank, pos=pose)
        limit = cfg["perception"]["periphery"]["tanh_clamp"]
        x = x + (pred[0].float().clamp(-limit, limit) - x) / (1 - tau) * d
        v = v + (pred[2].float().clamp(-limit, limit) - v) / (1 - tau) * d
    if test:
        if bank is not None:

            def same_fix(z):
                torch.testing.assert_close(z, fix)

            bank.look = same_fix
        chk = C.M.sample(
            den,
            [(81, 16), (9, 64), (8,)],
            command,
            mem,
            fix,
            cache,
            cfg,
            gen.manual_seed(seed),
            place=bank,
            pos=pose,
        )
        torch.testing.assert_close(x, chk[0], rtol=0, atol=0)
        torch.testing.assert_close(v, chk[2], rtol=0, atol=0)
    return x[:, 0], v[:, 0]


@torch.no_grad()
def main(dev, quick=False):
    if dev == "cuda":
        check_card()
    cases = panel()
    data = C.Data()
    reader = C.S.load_reader(C.W / "s1/results.reader.pt", C.W / "ckpt_10.pt", dev)
    m, cfg, ctl = C.make()
    m = m.to(dev)
    den = m.denoiser
    tc = cfg["edm"]["shortcut"]["context_signal"]
    tau = tc / den.k_max
    code = C.M.shortcut_code(tc, den.k_max.bit_length() - 1, den.k_max)
    old = np.load(OUT / "one.npz")
    n = 8 if quick else 16
    d = torch.device(dev)
    for j in range(0, len(cases), n):
        if not quick and (OUT / f"sweep{j:03d}.npz").exists():
            continue
        if dev == "cuda" and j % 128 == 0:
            check_card()
        i = cases[j : j + n, 0]
        c = data.gather(list(zip(old["ep"][i], old["t"][i] - 32)), 33)
        c = {k: x.to(d) for k, x in c.items()}
        ob = m.perception(c["frames"], c["fixation"])
        ri, rs = m.record.scan(ob.p, c["first"], m.record.zero(n, d))
        b = m.belief
        tokens = b.tokens(b.percept_embed(ob, rs), *(c[k] for k in ("reward", "terminated", "action")))
        bp = b(tokens[:, :64], b.initial(n, d))[0][:, 1::2]
        memory = b.memory(torch.cat((torch.zeros_like(bp[:, :1]), bp), 1))

        def pad(x):
            return torch.cat((x[:, :1].expand(-1, 8, *x.shape[2:]), x), 1)

        valid = pad(c["valid"])
        valid[:, :8] = False
        place = den.place
        run = place.run(
            place.empty(n, 8, d), pad(c["position"]), pad(c["ts"]), pad(ob.fix), pad(c["episode"]), valid, 8
        )
        C.M.place_context(
            den,
            tuple(pad(z) for z in ob.parts()),
            pad(c["prev_action"]),
            (pad(memory), pad(ri)),
            pad(ob.fix),
            pad(c["episode"]),
            valid,
            run,
            cfg,
            torch.Generator(device=dev).manual_seed(73501 + j),
            pos=pad(c["position"]),
        )
        reads = {k: z[:, 8:] for k, z in run.reads.items()}
        recent = slice(24, 32)
        prev = tuple(z[:, recent] for z in ob.parts())
        fix = ob.fix[:, -1:]
        cmd = c["prev_action"][:, -1:]
        pose = c["position"][:, -1:]
        last = C.M.PlaceReads(place, {s: r[:, -1:] for s, r in reads.items()})
        # Same fix as factual. Physical outputs are blind to the current fixation by construction.
        short = C.M.PlaceReads(place, {s: r[:, recent] for s, r in reads.items()})

        def context(parts):
            return C.GC.prefix_cache(
                den,
                parts,
                torch.full((n, 8), code, device=dev),
                c["prev_action"][:, recent],
                (memory[:, recent], ri[:, recent]),
                ob.fix[:, recent],
                short,
                c["position"][:, recent],
            )

        result = {"idx": i, "label": cases[j : j + n, 1]}

        def grade(k, x, v):
            f = reader(torch.cat([x[:, :63], v[:, None].expand(-1, 63, -1)], 2))
            result.setdefault(k + "_kind", []).append(f["kind"].softmax(-1).cpu().half().numpy())
            result.setdefault(k + "_terr", []).append(f["terr"].argmax(-1).cpu().byte().numpy())
            result.setdefault(k + "_mse", []).append((x - ob.p[:, -1]).square().mean(-1).cpu().numpy())

        for repeat in range(1 if quick else 2):
            seed = 4390000 + j + repeat * 3000
            noisy = C.M.context_noise(prev, tau, torch.Generator(device=dev).manual_seed(seed + 11))
            base = context(noisy)

            def arm(tag, cache, steps=4, with_bank=True, without_record=False):
                mem = memory[:, -1:], torch.zeros_like(ri[:, -1:]) if without_record else ri[:, -1:]
                test = j == 0 and repeat == 0 and tag in ("normal", "fine", "fast")
                p, v = phys(m, mem, cmd, pose, fix, cache, last if with_bank else None, seed, steps, test)
                grade(tag, p, v)

            arm("normal", base)
            arm("fast", base, 2)
            arm("fine", base, 8)
            arm("no_read", base, with_bank=False)
            arm("no_record", base, without_record=True)
            arm(
                "last_clean",
                context(tuple(torch.cat([a[:, :-1], b[:, -1:]], 1) for a, b in zip(noisy, prev))),
            )
            arm("all_clean", context(prev))
            arm("half", context(tuple(x * 0.5 + y * 0.5 for x, y in zip(noisy, prev))))
        for k, x in result.items():
            if isinstance(x, list):
                result[k] = np.stack(x, axis=1)
        if quick:
            output("parity", np.isfinite(result["normal_mse"]).all())
            break
        save(f"sweep{j:03d}", **result)
        if j % 64 == 0:
            output(j + n, torch.cuda.max_memory_allocated() if dev == "cuda" else 0)


if __name__ == "__main__":
    main("cpu" if "--cpu" in sys.argv else "cuda", "--quick" in sys.argv)
