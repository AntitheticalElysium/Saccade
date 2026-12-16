"""Separate held-out counterfactual test. Stream each full game from reset through the prior frame."""

from .common import C, OUT, R, log, guard, np, torch, save
from .extract import baseline, convert


@torch.no_grad()
def group(m, d, e, t, seed):
    b = m.belief
    B = len(e)
    dev = C.CPU
    den = m.denoiser
    carry = b.initial(B, dev)
    state = m.record.zero(B, dev)
    mem = C.M.PlaceStream(den.place, B, dev)
    cache = den.new_cache()
    pred = torch.zeros((B, 1, 256), device=dev)
    feat = {}
    for lo in range(0, max(t) + 1, 32):
        hi = min(lo + 32, max(t) + 1)
        batch = []
        for k, (i, time) in enumerate(zip(e, t)):
            # Right padding after each independent lane's last test. No lane reads another.
            batch.append(
                [
                    (int(i), k + 1, int(u), *d.tape[d.starts[i] + u]) if u <= time else None
                    for u in np.arange(lo, hi)
                ]
            )
        c = C.T.tensors(C.D.gather(d.ep, batch, sensor="artifacts/eda/s0"), dev)
        obs = m.perception(c["frames"], c["fixation"])
        ri, rs = m.record.scan(obs.p, c["first"], state)
        state = rs[:, -1].clone()
        tok = b.tokens(b.percept_embed(obs, rs), *(c[k] for k in ("reward", "terminated", "action")))
        y, h = b(tok, carry)
        p = torch.cat([pred, y[:, 1::2]], 1)
        pred = p[:, -1:]
        bm = b.memory(p[:, :-1])
        del rs
        for j in range(hi - lo):
            sl = slice(j, j + 1)
            pos = c["position"][:, sl]
            fix = c["fixation"][:, sl]
            mem.read(pos, c["ts"][:, sl], c["episode"][:, sl], fix)
            current = t == j + lo

            def capture(store):
                def hook(mod, inputs, out):
                    store.append(out[0])

                return den.blocks[-1].register_forward_hook(hook)

            parts = tuple(q[:, sl] for q in obs.parts())
            context = bm[:, sl], ri[:, sl]
            key = seed + lo + j
            if current.any():
                # Hold the matrix shapes and the carry fixed across the intervention.
                # Splitting a single token from the sequence changed a few CPU bf16 rounding sites.
                corrected = y[:, 2 * j : 2 * j + 1]
                options = []
                active = np.where(current)[0]
                for a0 in range(17):
                    changed = tok.clone()
                    changed[active, 2 * j + 1] = b.action(torch.full((len(active),), a0, dtype=torch.long))
                    replay, _ = b(changed, carry)
                    torch.testing.assert_close(replay[:, : 2 * j + 1], y[:, : 2 * j + 1], atol=0, rtol=0)
                    options.append(replay[:, 2 * j + 1])
                scores = torch.stack(options, 1)
                torch.testing.assert_close(
                    scores[active, c["action"][active, j]], y[active, 2 * j + 1], atol=0, rtol=0
                )
                raw = den.embed(parts, context, fix)[0]
                empty = baseline(den, pos, fix)
                donor = convert(den.place, {k: (v - empty[k]).roll(1, 0) for k, v in mem.reads.items()}, fix)
                other = {k: empty[k] + v for k, v in donor.items()}
                results = dict(
                    raw=raw[:, 0],
                    post=scores,
                    b=corrected[:, 0],
                    p=parts[0][:, 0],
                    v=parts[2][:, 0],
                    g=parts[1][:, 0],
                    fix=fix[:, 0],
                )
                for name, r in [("empty", empty), ("foreign", other)]:
                    stash = []
                    hk = capture(stash)
                    x = C.M.context_noise(
                        parts, m.cfg["edm"]["shortcut"]["context_signal"] / den.k_max, R.rng(key)
                    )
                    code = torch.full_like(
                        c["prev_action"][:, sl],
                        C.M.shortcut_code(
                            m.cfg["edm"]["shortcut"]["context_signal"], den.k_max.bit_length() - 1, den.k_max
                        ),
                    )
                    den.step(
                        x,
                        code,
                        c["prev_action"][:, sl],
                        context,
                        fix,
                        cache,
                        place=C.M.PlaceReads(den.place, r),
                        pos=pos,
                    )
                    hk.remove()
                    results[name] = stash[0][:, 0]
                stash = []
                hk = capture(stash)
            cache = C.M.context_pass(
                den,
                parts,
                c["prev_action"][:, sl],
                context,
                fix,
                cache,
                m.cfg,
                R.rng(key),
                place=mem,
                pos=pos,
            )
            if current.any():
                hk.remove()
                results["world"] = stash[0][:, 0]
                for name, a in results.items():
                    if name not in feat:
                        feat[name] = torch.zeros_like(a)
                    feat[name][current] = a[current]
        carry = h
    return {k: x.numpy() if k in ("b", "post", "fix") else x.half().numpy() for k, x in feat.items()}


def main():
    guard()
    m, _, _ = C.make()
    d = C.Data()
    z = np.load(C.OUT / "engine.npz")["choices"]
    for j, take in enumerate(np.argsort(z[:, 1]).reshape(-1, 8)):
        name = "state%03d" % j
        if (OUT / (name + ".npz")).exists():
            continue
        guard()
        ep, ts = z[take, :2].astype(int).T
        fx = group(m, d, ep, ts, 821140 + 10000 * j)
        save(name, ix=take, **fx)
        log(j, ts.min(), ts.max())


if __name__ == "__main__":
    main()
