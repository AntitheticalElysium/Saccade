"""Matched access to the factual log. Only existing prediction heads grade the read."""

from prepare import I, O, R, P, cache, M, T, DEV, setup, guard, root, np, torch, sys, json, time
from prior import Correction, nn, F
from judge_memory import score
import judge_memory as J
from alternate import stats
from types import SimpleNamespace as NS
import math, gc

J.R = R
J.P = P / "20261221_ap1_decision/run"


def save(name, v):
    (R / f"{name}.json").write_text(json.dumps(v, allow_nan=False, indent=1) + "\n")


def dataset(m, lo, hi):
    n = (hi - lo) * 24
    data = np.empty((n, 5000, 6, 256), np.float16)
    rows = []
    for g in range(lo, hi):
        meta = np.load(root(g) / f"meta{g}.npz")
        ok = meta["valid"] & ~meta["first"]
        a, t = np.where(ok)
        assert (ok.sum(1) == 5000).all()
        src = np.load(cache / f"features{g}.npy", mmap_mode="r")
        dst = data[(g - lo) * 24 : (g + 1 - lo) * 24].reshape(-1, 6, 256)
        dst[:, :4] = src[a, t - 1]
        dst[:, 4] = src[a, t, 3]
        dst[:, 5] = src[a, t, 0]
        if (cache / f"lower{g}.npy").exists():
            assert np.array_equal(
                dst[:, :2].reshape(24, 5000, 2, 256), np.load(cache / f"lower{g}.npy", mmap_mode="r")
            )
        else:
            import hashlib

            assert (
                hashlib.sha256(dst[:, :2].tobytes()).hexdigest()
                == json.loads((R / "tapes.json").read_text())[str(g)]["lower"]
            )
        rows.append(
            dict(
                life=meta["life"][ok],
                reward=meta["reward"][ok],
                done=meta["done"][ok],
                act=meta["act"][a, t - 1],
                varied=[bool(law) for law in json.load(open(root(g) / f"batch{g}.json"))["rules"]],
            )
        )
    get = lambda k: torch.tensor(np.concatenate([z[k] for z in rows]).reshape(n, 5000), device=DEV)
    l = get("life").long()
    first = l != F.pad(l[:, :-1], (1, 0), value=-1)
    r = get("reward").float()
    return NS(
        h=torch.from_numpy(data),
        l=l,
        first=first,
        r=r,
        dead=get("done").bool(),
        y=m.outcome.bin_of(r),
        act=get("act").long(),
        lo=lo,
        n=n,
        varied=np.concatenate([z["varied"] for z in rows]),
    )


def weights(q, k, value, first, state, mode):
    """Compute the same normalized kernel as a lookup in the log, with a queue of pending writes."""
    b, t, h = k.shape
    width = value.size(2)
    if state is None:
        total = k.new_zeros((b, h, width), dtype=torch.float64)
        start = torch.zeros(b, device=q.device, dtype=torch.long)
        queue = k.new_zeros((b, 5, h, width))
        cutoff = total
    else:
        total, start, queue, cutoff = state
    j = torch.arange(t, device=q.device)[None]
    last = torch.where(first, j, start[:, None]).cummax(1).values
    u = k[:, :, :, None] * value[:, :, None, :]
    full = torch.cat([queue, u], 1)
    prefix = torch.cat([total[:, None], total[:, None] + full.double().cumsum(1)], 1)
    ix = torch.arange(b, device=q.device)[:, None]
    legal = torch.maximum(j, 5 + last)
    read = prefix[ix, legal]
    if mode == "cut":
        barrier = torch.where((last >= 0)[..., None, None], prefix[ix, 5 + last], cutoff[:, None])
        read = read - barrier
        cutoff = barrier[:, -1].detach().clone()
    reply = (read.float() * q[:, :, :, None]).sum(2).clamp_min(0.0)
    carry = (
        prefix[:, t].detach().clone(),
        (last[:, -1] - t).clamp_min(-5),
        u[:, -5:].detach().clone(),
        cutoff,
    )
    return reply / reply.sum(-1, keepdim=True).clamp_min(1.0e-6), carry


def rows_read(q, k, value, first, state, mode, style="kernel"):
    B, T, H = k.shape
    if state is None:
        state = k[:, :0], value[:, :0], first[:, :0]
    ks, vs, fs = [torch.cat([prev, x], 1) for prev, x in zip(state, (k, value, first))]
    L = ks.size(1)
    i = torch.arange(L - T, L, device=q.device)[None, :, None]
    j = torch.arange(L, device=q.device)[None, None, :]
    life = fs.long().cumsum(1)
    later = life[:, -T:, None] > life[:, None, :]
    mask = (j < i - 5) & ~later if mode == "cut" else ((j < i - 5) | later)
    a = q @ ks.transpose(1, 2)
    if style == "kernel":
        a = a * mask
        a = a / a.sum(2, keepdim=True).clamp_min(1.0e-6)
    else:
        a = F.softmax(a.masked_fill(~mask, -torch.inf), -1).nan_to_num(0.0)
    return a @ vs, (ks.detach(), vs.detach(), fs.detach())


class Read(Correction):
    def __init__(self, tag):
        super().__init__()
        self.tag = tag
        self.parts = set(tag.split("+"))
        flags = self.parts
        if "viewkey" in flags:
            self.address = nn.Sequential(nn.LayerNorm(529), nn.Linear(529, 8))
        if "independent" in flags:
            self.key.reset_parameters()
        if "learned" in flags:
            self.value = nn.Sequential(nn.Linear(2, 96), nn.SiLU(), nn.Linear(96, 256))
        if "latent" in flags or "sensor" in flags or "delta" in flags or "joint" in flags or "field" in flags:
            self.value = nn.Sequential(nn.LayerNorm(256), nn.Linear(256, 256))
        if "joint" in flags:
            self.extra = nn.Linear(256, 96, bias=False)
        if "softmax" in flags:
            self.toq = nn.Linear(256, 32)
            self.tok = nn.Linear(256, 32)
            self.tok.load_state_dict(self.toq.state_dict())

    def forward(self, m, x, first, y, reward, dead, act, state, mode):
        flags = self.parts
        index = int("percept" not in flags)
        h = self.n(x[:, :, index])
        query = self.query(h).softmax(-1)
        key = self.key(self.n(x[:, :, 1])).softmax(-1)
        if "viewkey" in flags:
            key = self.address(torch.cat([x[:, :, 3], x[:, :, 4], F.one_hot(act, 17).float()], 2)).softmax(-1)
        if "perceptkey" in flags:
            key = self.key(self.n(x[:, :, 0])).softmax(-1)
        if "softmax" in flags:
            query = self.toq(h) / math.sqrt(32)
            key = self.tok(self.n(x[:, :, 1]))
        if "pooled" in flags:
            query = torch.ones_like(query[:, :, :1])
            key = torch.ones_like(key[:, :, :1])
        pair = torch.stack([M.SYMLOG(reward), dead.float()], 2)
        value = F.one_hot(y, 256).float()
        if "learned" in flags:
            value = self.value(pair).softmax(2)
        if "field" in flags:
            value = self.value(m.belief.outcome_in(pair)).softmax(2)
        if "scalar" in flags:
            # This linear two-channel representation preserves the mean of each quantity.
            a, b = pair.unbind(-1)
            value = torch.stack([1 + a, 1 - a, b, 1 - b], -1).expand(-1, -1, 4).repeat(1, 1, 64) / 192.0
        if "latent" in flags:
            value = self.value(x[:, :, 5]).softmax(2)
        if "sensor" in flags:
            value = self.value(x[:, :, 4]).softmax(2)
        if "delta" in flags:
            value = self.value(x[:, :, 5] - x[:, :, 1]).softmax(2)
        if "joint" in flags:
            value = torch.cat([value, self.value(x[:, :, 5]).softmax(2)], 2) * 0.5
        if mode == "flat":
            query = torch.ones_like(query) / query.size(-1)
        if mode == "deny" or "none" in flags:
            response = torch.zeros_like(value)
            cache = None
        elif "softmax" in flags:
            response, cache = rows_read(query, key, value, first, state, mode, "softmax")
        else:
            response, cache = weights(query, key, value, first, state, mode)
        if "joint" in flags:
            response = response * 2
        if "identity" in flags:
            response = 16 * response
        else:
            response = 16 * ((response + 1.0e-9).sqrt() - math.sqrt(1.0e-9))

        def delta(val):
            a = torch.cat([h, val[:, :, :256]], -1)
            if "joint" in flags:
                return self.read[2](self.read[1](self.read[0](a) + self.extra(val[:, :, 256:])))
            return self.read(a)

        if mode == "drop_outcome":
            response = torch.cat([response[:, :, :256] * 0, response[:, :, 256:]], 2)
        if mode == "drop_scene":
            response = torch.cat([response[:, :, :256], response[:, :, 256:] * 0], 2)
        msg = delta(response)
        if "silent" in flags:
            msg = msg - delta(torch.zeros_like(response))
        if mode == "base":
            msg = msg * 0
        return index, msg, cache


def prefix(m, net, x, first, y, reward, dead, act, state, mode):
    (c, past) = state
    index, msg, store = net(m, x, first, y, reward, dead, act, past, mode)
    seq = first.long().cumsum(1).repeat_interleave(2, 1)
    h = torch.stack(
        [x[:, :, 0] + msg if not index else x[:, :, 0], x[:, :, 1] + msg if index else x[:, :, 1]], 2
    ).flatten(1, 2)
    dest = []
    with T.autocast(DEV, m.cfg):
        for i in range(3, 6):
            z, st = m.belief.mixers[i](m.belief.norms[i](h), c[i - 3], seq)
            h = h + z
            dest.append(M.Mamba3Carry(*[getattr(st, a).detach() for a in ["angle", "ssm", "k", "v"]]))
        pri = m.belief.final_norm(h[:, 1::2])
        feat = m.outcome.features(pri, None)
    return feat, (dest, store), msg, pri


def run_epoch(m, net, d, mode="intact", epoch=0, opt=None, short=False, keep=False):
    ids = np.arange(d.n) if opt is None else np.random.default_rng(5401 + epoch).permutation(d.n)
    valid = ids[:12] if short else ids
    results = []
    amps = []
    activations = []
    for j in range(0, len(valid), 12):
        if j % 72 == 0:
            guard()
        idx = ids[j : j + 12]
        state = m.belief.initial(12, DEV)[3:], None
        if hasattr(net, "start"):
            net.start(m, d, idx)
        acc = []
        for t in range(0, 256 if short else 5000, 128):
            sl = slice(t, t + 128)
            h = d.h[idx, sl].to(DEV, dtype=torch.float)
            r = d.r[idx, sl]
            dead = d.dead[idx, sl]
            feat, state, msg, pri = prefix(
                m, net, h, d.first[idx, sl], d.y[idx, sl], r, dead, d.act[idx, sl], state, mode
            )
            with T.autocast(DEV, m.cfg):
                a = m.outcome.reward_logp(feat, r)
                b = F.logsigmoid(m.outcome.cont_logit(feat, r).float() * torch.where(dead, -1.0, 1.0))
            if opt:
                opt.zero_grad(set_to_none=True)
                loss = -(a + b).mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1, error_if_nonfinite=True)
                opt.step()
            acc.append(torch.stack([a, b], 2).detach())
            amps.append((msg.detach().norm(dim=2) / h[:, :, 1].norm(dim=2).clamp_min(1.0e-6)).mean())
            if keep:
                activations.append(pri.detach().cpu().numpy())
        results.append(torch.cat(acc, 1).cpu().numpy())
    if keep:
        return np.concatenate(
            [np.concatenate(activations[i : i + 40], axis=1) for i in range(0, len(activations), 40)]
        )
    return np.concatenate(results), float(torch.stack(amps).mean())


def path(tag, seed):
    return cache / f"{tag}_{seed}"


def getnet(tag):
    if tag.startswith("legacy"):
        import archive_heads as legacy

        return legacy.Encounter(tag)
    return Read(tag)


def fit(m, tr, dev, tag, seed):
    f = path(tag, seed)
    if f.with_suffix(".npz").exists():
        return
    tic = time.time()
    torch.manual_seed(seed)
    net = getnet(tag).to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=0.001, weight_decay=0.01)
    logs = []
    for e in range(3):
        net.train()
        z, amp = run_epoch(m, net, tr, epoch=e, opt=opt)
        logs.append([-z.mean((0, 1)).sum().item(), amp])
        print("fit", tag, seed, e, logs[-1], round(time.time() - tic, 2), flush=True)
    assert not any(p.grad is not None for p in m.parameters())
    out = {}
    net.eval()
    with torch.no_grad():
        for mode in ["intact", "cut", "deny"] + (["drop_outcome", "drop_scene"] if "joint" in tag else []):
            out[mode], magnitude = run_epoch(m, net, dev, mode)
            print("dev", tag, mode, -out[mode].mean((0, 1)).sum(), magnitude, flush=True)
    torch.save(net.state_dict(), f.with_suffix(".pt"))
    np.savez_compressed(f.with_suffix(".npz"), curve=np.array(logs), **out)
    del net, opt
    gc.collect()
    torch.cuda.empty_cache()


def parity(m, d):
    torch.manual_seed(48381)
    x, y = (
        torch.randn(3, 43, 8, device=DEV, requires_grad=True).softmax(2),
        torch.randn(3, 43, 8, device=DEV, requires_grad=True).softmax(2),
    )
    log_v = torch.randn(3, 43, 256, device=DEV, requires_grad=True)
    val = log_v.softmax(2)  # Differentiate the actual write projection, which has unit L1 mass.
    f = torch.rand(3, 43, device=DEV) < 0.09
    f[:, 0] = True
    info = {}
    for mode in ("intact", "cut"):
        results = []
        for method in [weights, rows_read]:
            state = None
            ans = []
            for j, k in [(0, 13), (13, 25), (25, 43)]:
                z, state = method(x[:, j:k], y[:, j:k], val[:, j:k], f[:, j:k], state, mode)
                ans.append(z)
            results.append(torch.cat(ans, 1))
        loss = torch.randn_like(results[0])
        deltas = [
            (p - q).abs().max().item()
            for p, q in zip(
                torch.autograd.grad((results[0] * loss).sum(), [x, y, log_v], retain_graph=True),
                torch.autograd.grad((results[1] * loss).sum(), [x, y, log_v], retain_graph=True),
            )
        ]
        err = (results[0] - results[1]).abs().max().item()
        print("parity", err, deltas, flush=True)
        assert err < 2.0e-6 and max(deltas) < 2.0e-5
        info[mode] = [err, *deltas]
    # Reuse the previous fitted anchor, verify the entire native upper recurrence before comparing.
    net = Read("fact").to(DEV)
    src = P / "20261221_ap1_decision/run"
    net.load_state_dict(torch.load(src / "inside_all.pt", weights_only=True, map_location=DEV))
    with torch.no_grad():
        z, _ = run_epoch(m, net, d, "intact")
        ref = np.load(src / "inside_all.npz")["intact"]
        delta = abs(z - ref)
        info.update(mean=float(delta.mean()), maximum=float(delta.max()))
        # Compare implementation paths on the identical shared physical tape.
        same_inputs = (d.h[:, :, :2].contiguous(), d.l, d.r, d.dead, d.y)
        old, _ = I.epoch(m, net, same_inputs, "all", "intact")
        info["on_same_features"] = float(abs(z - old).max())
        info["historical_signed"] = float((z - ref).mean())
        assert np.array_equal(z, old)
        assert abs(info["historical_signed"]) < 0.0001
    print(info, flush=True)
    save("parity", info)


if __name__ == "__main__":
    setup()
    m = I.model("control", DEV)
    dev = dataset(m, 37, 41)
    if sys.argv[1] == "parity":
        parity(m, dev)
    else:
        tr = dataset(m, 28, 37)
        for arg in sys.argv[1:]:
            tag, seed = arg.split(":")
            fit(m, tr, dev, tag, int(seed))
