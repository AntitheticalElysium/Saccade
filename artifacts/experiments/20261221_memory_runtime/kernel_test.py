"""Paired outputs and eight path derivatives against the Phase 5 expression on physical histories."""

from fast import *
from writer import segment as weighted


def relative(v, w):
    return dict(
        max=float((v - w).abs().max().detach()),
        rel=float(((v - w).norm() / w.norm().clamp_min(1.0e-7)).detach()),
    )


def test(near, Tlen, b=1, soft=2, mixed=False, bonus=False, iterations=2):
    torch.manual_seed(41)
    m = NS(visual=Vision(soft).to(dev), denoiser=NS(place=None))
    h = m.visual
    state = torch.load(RUN / "joint/final.pt", weights_only=False, map_location="cpu", mmap=True)
    h.load_state_dict({k[7:]: v for k, v in state["m"].items() if k.startswith("visual.")})
    n = near + Tlen
    lanes = [lane(28, j, n=n) for j in ([20, 0][:b])]
    t = np.broadcast_to(np.arange(near - P, n), (b, Tlen + P))
    dt = torch.bfloat16 if mixed else torch.float32
    key = torch.randn(b, n, N, 64, device=dev, dtype=dt).float().requires_grad_()
    v = torch.randn(b, n, N, 16, device=dev, dtype=dt).float().requires_grad_()
    q = torch.randn(t.size * N, 64, device=dev, dtype=dt).float().requires_grad_()
    null = torch.randn(len(q), 4, device=dev, dtype=dt).float().requires_grad_()
    rel = torch.randn(b * n, device=dev) * 0.3 if bonus else q.new_empty((0,))
    base = offsets(lanes, t, n)
    sim = similarity()
    num, ii, clock, col = pairs(lanes, t, n)
    # At the birth boundary a single current location cannot yield duplicate entries at one time.
    assert (np.diff(col) >= 0).all()
    assert np.allclose(sim.cpu().numpy()[ii % N, col % N], clock[:, 1])
    starts = np.r_[0, num.cumsum()]
    grad = torch.randn(len(q), 4, 16, device=dev)
    active = (slice(None), slice(near, None))
    params = [q, null, key, v, *h.clock.parameters()]

    def slow():
        out = []
        chunks = [0]
        for x in range(1, len(starts) - 1):
            if starts[x] - starts[chunks[-1]] > 97000:
                chunks.append(x)
        chunks.append(len(num))
        for i, j in zip(chunks, chunks[1:]):
            a, c = starts[i], starts[j]
            idx = gpu(ii[a:c])
            dest = gpu(col[a:c] - i)

            def block(q, null, k, val, idx, dest, cl, end):
                add = rel[idx // N] if bonus else None
                with torch.autocast("cuda", torch.bfloat16, enabled=mixed):
                    f = h.clock(cl)
                return weighted(q, null, k, val, f, idx, dest, None, end, soft, add)

            args = (
                q[i:j],
                null[i:j],
                key.reshape(-1, 64),
                v.reshape(-1, 16),
                idx,
                dest,
                gpu(clock[a:c]),
                gpu(starts[i + 1 : j + 1] - a),
            )
            out.append(checkpoint(block, *args, use_reentrant=False, preserve_rng_state=False))
        y = torch.cat(out)
        return y.detach(), torch.autograd.grad(y, params, grad)

    def fast():
        y = apply(h, q, null, key.view(-1, 64), v.view(-1, 16), base, sim, rel, Tlen + P, Tlen, n)
        return y.detach(), torch.autograd.grad(y, params, grad)

    a, ga = fast()
    c, gc = slow()
    d = dict(output=relative(a, c))
    for name, left, right in zip(["query", "empty", "key", "value", "a", "b", "w", "bias"], ga, gc):
        if name in ("key", "value"):
            left, right = left[active], right[active]
        d[name] = relative(left.float(), right.float())
    a2, gb = fast()
    assert torch.equal(a, a2) and all(torch.equal(x, y) for x, y in zip(ga, gb))
    times = []
    for _ in range(iterations):
        torch.cuda.synchronize()
        tic = time.monotonic()
        fast()
        torch.cuda.synchronize()
        times.append(time.monotonic() - tic)
    print(
        near,
        Tlen,
        b,
        soft,
        mixed,
        bonus,
        "rows",
        len(ii),
        "ms",
        round(np.median(times) * 1000, 3),
        [round(v["rel"], 7) for v in d.values()],
        flush=True,
    )
    return dict(errors=d, ms=float(1000 * np.median(times)), pairs=len(ii), max_sightings=int(num.max()))


def run():
    start()
    if "poly" in sys.argv:
        Vision.interpolate = True
    results = []
    for args in [
        (0, 64),
        (178, 64, 2),
        (2372, 128, 1, 2, False, True),
        (80, 64, 1, 4),
        (960, 64, 1, 2, True),
        (2244, 256, 1, 2, True, True),
    ]:
        r = test(*args)
        results.append(r)
        save("kernel_poly" if "poly" in sys.argv else "kernel", results)


if __name__ == "__main__":
    run()
