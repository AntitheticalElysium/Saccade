"""Does knowledge survive the ordinary AP1 read boundary? No event, game or identity labels in learning."""

from prior import R, P, sys, np, json, torch, F, model, loader, Correction, time
from judge_memory import score
from pathlib import Path


def expose(q, k, y, l, arm, channels, mode="intact"):
    b, t, h = k.shape
    if arm == "pooled":
        q, k = q.new_ones((b, t, 1)), k.new_ones((b, t, 1))
    if mode == "wrong":
        # Permute complete histories only for the cross-life analysis below.
        raise ValueError(mode)
    if mode == "mean":
        q = torch.ones_like(q) / q.size(2)
    i = torch.arange(t, device=l.device)[None, :].expand(b, -1)
    start = torch.where(l != F.pad(l[:, :-1], (1, 0), value=-1), i, 0).cummax(1).values
    # Row i holds observation i, action i and y_i received at observation i+1.
    end = torch.maximum(start, i - 5)
    yi = torch.searchsorted(channels, y)
    one = F.one_hot(yi, len(channels)).float()
    val = k[:, :, :, None] * one[:, :, None, :]
    prefix = F.pad(val.double().cumsum(1), (0, 0, 0, 0, 1, 0))
    lane = torch.arange(b, device=l.device)[:, None]
    state = prefix[lane, end]
    if arm == "truncated":
        stop = prefix[lane, torch.minimum(end, (i // 64) * 64)]
        state = state + (stop.detach() - stop)
    if arm == "life" or mode == "cut":
        state = state - prefix[lane, start]
    mix = (q[:, :, :, None] * state.float()).sum(2)
    hist = mix / mix.sum(2, keepdim=True).clamp_min(1e-6)
    out = q.new_zeros((b, t, 256))
    return out.index_copy(2, channels, hist)


def slow(q, k, y, l, arm):
    output = []
    state = torch.zeros(q.shape[0], q.shape[2], 256, dtype=q.dtype, device=q.device)
    pending = []
    for i in range(q.shape[1]):
        if i > 0:
            reset = l[:, i] != l[:, i - 1]
            if arm == "life":
                state = state * (~reset)[:, None, None]
            for r in range(len(pending)):
                if arm != "life":
                    state = state + pending[r] * reset[:, None, None]
                pending[r] = pending[r] * (~reset)[:, None, None]
        if len(pending) > 5:
            state = state + pending.pop(0)
        hist = (q[:, i, :, None] * state).sum(1)
        output.append(hist / hist.sum(-1, keepdim=True).clamp_min(1.0e-6))
        pending.append(k[:, i, :, None] * F.one_hot(y[:, i], 256)[:, None, :])
    return torch.stack(output, 1)


def check(dev):
    torch.manual_seed(114)
    n = 81
    l = (torch.rand(4, n, device=dev) < 0.15).long().cumsum(1)
    y = torch.randint(20, (4, n), device=dev)
    q, k = [torch.randn(4, n, 8, device=dev, requires_grad=True).softmax(2) for _ in range(2)]
    ch = torch.arange(20, device=dev)
    result = {}
    for name in ("life", "all"):
        actual = expose(q, k, y, l, name, ch)
        if name == "all":
            clipped = expose(q, k, y, l, "truncated", ch)
            assert torch.equal(clipped, actual)
            test = torch.autograd.grad(clipped[:, 64, 0].sum(), k)[0]
            assert not torch.count_nonzero(test)
        ref = slow(q, k, y, l, name)
        torch.testing.assert_close(actual, ref, atol=1.0e-6, rtol=1.0e-6)
        scale = torch.randn_like(actual)
        grad_delta = []
        for a, b in zip(
            torch.autograd.grad((actual * scale).sum(), (q, k)),
            torch.autograd.grad((ref * scale).sum(), (q, k)),
        ):
            grad_delta.append((a - b).abs().max().item())
            torch.testing.assert_close(a, b, rtol=2e-5, atol=2e-5)
        yy = y.clone()
        yy[:, 17:] = (yy[:, 17:] + 1) % 20
        alt = expose(q, k, yy, l, name, ch)
        assert torch.equal(alt[:, :18], actual[:, :18])
        assert not torch.equal(alt, actual)
        result[name] = dict(max_delta=(actual - ref).abs().max().item(), grad=grad_delta, causal=True)
    print("parity", result, flush=True)
    return result


def predict(net, feat, y, l, arm, ch, mode="intact"):
    x = net.n(feat)
    q, k = net.query(x).softmax(2), net.key(x).softmax(2)
    u = expose(q, k, y, l, arm, ch, mode)
    if mode == "empty":
        u = u * 0
    return net.read(torch.cat([x, 16 * ((u + 1.0e-9).sqrt() - np.sqrt(1.0e-9))], 2))


def train():
    sys.path.insert(0, str(P / "20261220_aw1_campaign"))
    from net import DEV, guard, setup

    setup()
    parity = check(DEV)
    m = model("control", DEV).outcome
    H, Y, L, _ = loader(m, DEV)
    ch = Y[:216].unique()
    assert torch.isin(Y, ch).all()
    for seed in (3231, 3232, 3233):
        for arm in ("all", "life", "pooled", "truncated"):
            name = f"scan_{arm}_{seed}"
            dest = R / "run" / (name + ".npz")
            if dest.exists():
                continue
            torch.manual_seed(seed)
            net = Correction().to(DEV)
            opt = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.01)
            rg = np.random.default_rng(seed)
            tic = time.time()
            for epoch in range(12):
                guard()
                total = torch.tensor(0.0, device=DEV)
                for ids in np.split(rg.permutation(216), 36):
                    h, y, l = H[ids].float(), Y[ids], L[ids]
                    logits = m.reward(h) + predict(net, h, y, l, arm, ch)
                    loss = F.cross_entropy(logits.flatten(0, 1), y.flatten())
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 1, error_if_nonfinite=True)
                    opt.step()
                    total += loss.detach()
                if epoch in (0, 5, 11):
                    print(name, epoch, float(total / 36), round(time.time() - tic), flush=True)
            with torch.no_grad():
                results = {}
                for ids in np.split(np.arange(216, 312), 16):
                    h, y, l = H[ids].float(), Y[ids], L[ids]
                    for key in ["intact", "cut", "empty", "mean"]:
                        lp = (
                            (m.reward(h) + predict(net, h, y, l, arm, ch, key))
                            .log_softmax(-1)
                            .gather(2, y[:, :, None])
                            .squeeze(-1)
                        )
                        results.setdefault(key, []).append(lp.cpu().numpy())
                results = {k: np.concatenate(u) for k, u in results.items()}
                zeros = L[216:].cpu().numpy() == 0
                np.testing.assert_allclose(results["intact"][zeros], results["cut"][zeros], atol=1e-5, rtol=0)
                np.savez_compressed(dest, **results)
                torch.save(net.state_dict(), R / "run" / (name + ".pt"))
    (R / "scan_parity.json").write_text(
        json.dumps(dict(check=parity, peak=torch.cuda.max_memory_allocated() / 2**30), indent=1) + "\n"
    )


def judge():
    def get(a, k):
        return np.stack([np.load(R / "run" / f"{a}_{i}.npz")[k] for i in (3231, 3232, 3233)])

    x = {k: get("scan_" + k, "intact") for k in ("life", "all", "pooled")}
    x["none"] = get("none", "intact")
    for k in ("none", "pooled", "life"):
        x["all-" + k] = x["all"] - x[k]
    x["life-none"] = x["life"] - x["none"]
    for k in ("cut", "mean", "empty"):
        x["all-" + k] = x["all"] - get("scan_all", k)
    x["truncated"] = get("scan_truncated", "intact")
    for tag in ("all", "life", "none", "pooled"):
        x["truncated-" + tag] = x["truncated"] - x[tag]
    x["truncated-cut"] = x["truncated"] - get("scan_truncated", "cut")
    score(x, "scan")


if __name__ == "__main__":
    if "cpu" in sys.argv:
        check("cpu")
    else:
        if "judge" not in sys.argv:
            train()
        judge()
