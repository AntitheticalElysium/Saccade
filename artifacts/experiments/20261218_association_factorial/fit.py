"""Balanced natural sensory prediction. No learned answer decoder or source-identity training."""

from access import Access, ARMS, SEEDS, N, ROOT, RUN, dataset, load_features, rows
import torch
import numpy as np
import json
import sys
import time
import hashlib


def indices(data, n, seed):
    rng = np.random.default_rng(seed)
    k = data["world"]
    keys, inv = np.unique(k, return_inverse=True)
    ids = np.argsort(k, kind="stable")
    counts = np.bincount(inv.ravel())
    starts = counts.cumsum() - counts
    # All contexts of a set distinct. Shuffle within stratum-independent fitting mix.
    p = rng.integers(len(keys), size=(n, 32, N))
    v = np.any(np.diff(np.sort(p, 2), axis=2) == 0, 2)
    while v.any():
        p[v] = rng.integers(len(keys), size=(v.sum(), N))
        v = np.any(np.diff(np.sort(p, 2), axis=2) == 0, 2)
    index = ids[starts[p] + (rng.random(p.shape) * counts[p]).astype(int)]
    assert (np.diff(np.sort(k[index], 2), axis=2) > 0).all()
    return index


def loss(model, data, ix, ordering):
    features, valid = data
    d = features[ix].float()
    mem = rows(d, valid[ix])
    # Six units apart is direct, twelve indirect. The query contains only the aperture.
    # Direct retrospective and present B prompts use the same B cue, before seeing the endpoint.
    a = d[:, :, 6]
    b = d[:, :, 2]
    ask = torch.cat([a, a, b, b], 1)
    ref = torch.cat([d[:, :, 7], d[:, :, 1], d[:, :, 5], d[:, :, 3]], 1)
    req = torch.tensor([1, 0, 0, 2], device=ix.device).repeat_interleave(N)[None].expand(len(ix), -1)
    out = model(mem, ask, req, order=ordering)
    error = (out - ref).square().reshape(len(ix), 4, -1).mean((0, 2))
    return 0.625 * error[0] + 0.125 * error[1:].sum(), error


def order_test(net, data, ix):
    a, ok = data
    d = a[ix].float()
    ask = d[:, :, 6]
    m = rows(d, ok[ix])
    req = torch.ones_like(ix)
    y = net(m, ask, req, return_info=True)
    z = net(m, ask, req, order=torch.rand(len(ix), 3 * N, device=ix.device).argsort(1), return_info=True)
    for left, right in zip(y, z):
        torch.testing.assert_close(left, right, rtol=1e-4, atol=2e-5)
    key = torch.arange(N * 3, device=ix.device) % 3
    if net.bind:
        assert not y[-1][:, key[None, :] >= key[:, None]].any()
    else:
        assert not y[-1][:, ~torch.eye(3 * N, device=ix.device, dtype=torch.bool)].any()
    # No use of masked records. No signal from the answer frame in this function.
    r1 = m[2].clone()
    r1[:, :, 2] = False
    y1 = net((m[0], m[1], r1), ask, req)
    r2 = m[0].clone()
    r3 = m[1].clone()
    r2[:, :, 2] += 2
    r3[:, :, 2] -= 2
    y2 = net((r2, r3, r1), ask, req)
    torch.testing.assert_close(y1, y2, rtol=0, atol=0)
    if not net.feedback:
        torch.testing.assert_close(y[0], net(m, ask, req, cut_refine=True), rtol=0, atol=0)
    if not net.bind:
        torch.testing.assert_close(y[0], net(m, ask, req, cut_keys=True), rtol=0, atol=0)
    blank = net((m[0], m[1], r1 & False), ask, req)
    assert blank.count_nonzero() == 0


def main(smoke):
    device = "cpu" if "--cpu" in sys.argv else "cuda"
    if device == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.52)
        torch.backends.cuda.matmul.allow_tf32 = True
    tic = time.monotonic()
    steps = 5 if smoke else 2000
    tr, va = dataset("train"), dataset("valid")
    assert not np.intersect1d(tr["world"], va["world"]).size
    print("split", *((len(x["rows"]), len(set(x["world"]))) for x in (tr, va)), flush=True)
    train = load_features(tr, device)
    valid = load_features(va, device)
    for seed in SEEDS:
        if smoke and seed != SEEDS[0]:
            break
        order = indices(tr, steps, seed)
        ix = torch.tensor(order, device=device)
        reorder = torch.tensor(
            np.random.default_rng(seed + 731).random((steps, 32, 3 * N)).argsort(2), device=device
        )
        val = torch.tensor(indices(va, 8, 1984).reshape(-1, N), device=device)
        for arm in ARMS:
            path = RUN / f"{arm}_{seed}.pt"
            if not smoke and path.exists():
                continue
            torch.manual_seed(seed)
            net = Access(arm).to(device)
            with torch.no_grad():
                order_test(net, train, ix[0])
            optim = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.002, fused=device == "cuda")
            stats = []
            for j in range(steps):
                lr = (
                    0.002
                    * min((j + 1) / 50, 1.0)
                    * (0.55 + 0.45 * np.cos(np.pi * max(j - 50, 0) / (2000 - 50)))
                )
                optim.param_groups[0]["lr"] = lr
                optim.zero_grad(set_to_none=True)
                value, errors = loss(net, train, ix[j], reorder[j])
                value.backward()
                norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
                optim.step()
                if j == 0 or (j + 1) % 250 == 0 or j + 1 == steps:
                    with torch.no_grad():
                        _, ref = loss(net, valid, val, None)
                    stats.append(
                        dict(step=j + 1, grad=float(norm), train=errors.detach().tolist(), valid=ref.tolist())
                    )
                    if j == 0 or j + 1 == steps:
                        print(
                            seed,
                            arm,
                            j + 1,
                            np.round(ref.tolist(), 4),
                            round(time.monotonic() - tic, 1),
                            flush=True,
                        )
            with torch.no_grad():
                order_test(net, valid, val[:16])
            if not smoke:
                info = dict(
                    seed=seed,
                    arm=arm,
                    nparams=sum(p.numel() for p in net.parameters()),
                    stats=stats,
                    batch_hash=hashlib.sha256(order.tobytes()).hexdigest(),
                )
                tmp = path.with_suffix(".tmp")
                torch.save(dict(state=net.state_dict(), **info), tmp)
                tmp.replace(path)
                (ROOT / f"{arm}_{seed}.json").write_text(json.dumps(info, indent=1) + "\n")


if __name__ == "__main__":
    main("--smoke" in sys.argv)
