"""Causal single-read intervention just before Mamba mixer four. No policy or synthetic target."""

from pathlib import Path
from outcomes import R, D, P, model, sys, np, torch, json, T, M
from scan import Correction, F, slow
from judge_memory import score
import time, math

sys.path.insert(0, str(P / "20261220_aw1_campaign"))
from net import DEV, setup, guard

cache = R / "run"


@torch.inference_mode()
def extract(m, g):
    file = cache / f"lower{g}.npy"
    if file.exists():
        return
    streams = dict(np.load(D / f"meta{g}.npz"))
    data = [np.load(D / f"{g}_{k}.npy", mmap_mode="r") for k in ("p", "g", "v", "fix")]
    length = int(streams["length"].max())
    h = np.zeros((24, length, 2, 256), np.float16)
    for i in range(0, 24, 4):
        part = slice(i, i + 4)
        carry = m.belief.initial(4, DEV)
        rec = m.record.zero(4, DEV)
        for t in range(0, length, 64):
            seg = part, slice(t, min(t + 64, length))
            get = lambda v: torch.from_numpy(v[seg].copy()).to(DEV)
            obs = M.Percept(*[get(v).float() for v in data[:3]], get(data[3]).long().clamp(1, 7))
            first = get(streams["first"])
            ac = get(streams["act"]).long().clamp_min(0)
            rew = get(streams["reward"]).float()
            done = get(streams["done"])
            seq = first.long().cumsum(1).repeat_interleave(2, 1)
            with T.autocast(DEV, m.cfg):
                _, rs = m.record.scan(m.record.input(obs.p, obs.g, obs.fix), first, rec)
                rec = rs[:, -1].clone()
                x = m.belief.tokens(m.belief.percept_embed(obs, rs), rew, done, ac)
                dest = []
                for layer in range(3):
                    z, ca = m.belief.mixers[layer](m.belief.norms[layer](x), carry[layer], seq)
                    x = x + z
                    dest.append(ca)
                carry = dest
                h[seg] = x.unflatten(1, (-1, 2)).half().cpu().numpy()
    valid = streams["valid"] & ~streams["first"]
    selection = np.where(valid[:, :length])
    out = h[selection[0], selection[1] - 1].reshape(24, 5000, 2, 256)
    assert np.isfinite(out).all() and (out[:, :, :, 0] != 0).any()
    target = file.with_suffix(".tmp.npy")
    np.save(target, out)
    target.replace(file)
    print("extracted", g, flush=True)


def observations(g):
    a = np.load(D / f"meta{g}.npz")
    valid = a["valid"] & ~a["first"]
    assert (valid.sum(1) == 5000).all()
    return {k: a[k][valid].reshape(24, 5000) for k in ("life", "reward", "done")}


def dataset(m, lo, hi):
    arr = np.concatenate([np.load(cache / f"lower{g}.npy", mmap_mode="r") for g in range(lo, hi)])
    obs = [observations(g) for g in range(lo, hi)]
    t = lambda k: torch.tensor(np.concatenate([q[k] for q in obs]), device=DEV)
    r = t("reward").float()
    return torch.from_numpy(arr), t("life").long(), r, t("done").bool(), m.outcome.bin_of(r)


def receive(q, k, y, l, arm, state, mode):
    # Compress the complete learned associations. The five most recent outcomes are not yet eligible.
    B, N = y.shape
    if arm == "none" or mode == "deny":
        return q.new_zeros(B, N, 256), None
    if arm == "pooled":
        q = torch.ones_like(q[:, :, :1])
        k = torch.ones_like(k[:, :, :1])
    width = k.size(2)
    if state is None:
        accumulated = q.new_zeros(B, width, 256).double()
        anchor = accumulated
        life_start = torch.zeros(B, device=q.device, dtype=torch.long)
        backlog = q.new_zeros(B, 5, width, 256)
    else:
        accumulated, life_start, backlog, anchor = state
    j = torch.arange(N, device=q.device)[None, :]
    last = torch.where(l, j, life_start[:, None]).cummax(1).values
    area = k[:, :, :, None] * F.one_hot(y, 256).float()[:, :, None, :]
    vals = torch.cat([backlog, area], 1)
    z = torch.cat([accumulated[:, None], accumulated[:, None] + vals.double().cumsum(1)], 1)
    end = torch.maximum(j, 5 + last)
    lane = torch.arange(B, device=q.device)[:, None]
    read = z[lane, end]
    if mode == "cut":
        key0 = torch.where((last >= 0)[:, :, None, None], z[lane, 5 + last], anchor[:, None])
        read = read - key0
        anchor = key0[:, -1].detach().clone()
    read = read.float()
    r = (read * q[:, :, :, None]).sum(2).clamp_min(0)
    nxt = (z[:, N].detach().clone(), (last[:, -1] - N).clamp_min(-5), area[:, -5:].detach().clone(), anchor)
    return r / r.sum(2, keepdims=True).clamp_min(1.0e-6), nxt


def check():
    rg = torch.Generator(device=DEV).manual_seed(150)
    q, k = [torch.randn(4, 99, 8, generator=rg, device=DEV).softmax(2) for _ in range(2)]
    y = torch.randint(256, (4, 99), generator=rg, device=DEV)
    first = torch.rand((4, 99), generator=rg, device=DEV) < 0.11
    first[:, 0] = True
    err = {}
    for mode in ("intact", "cut"):
        carry = None
        arr = []
        for lo in range(0, 99, 11):
            s = slice(lo, lo + 11)
            r, carry = receive(q[:, s], k[:, s], y[:, s], first[:, s], "all", carry, mode)
            arr.append(r)
        raw = slow(q, k, y, first.long().cumsum(1), "all" if mode == "intact" else "life")
        change = (torch.cat(arr, 1) - raw).abs().max().item()
        assert change < 1e-5, change
        err[mode] = change
    print("verified read", err, flush=True)
    return err


def forward(m, net, x, first, y, state, arm, mode):
    c, store = state
    h = net.n(x[:, :, 1])
    q, k = net.query(h).softmax(2), net.key(h).softmax(2)
    r, store = receive(q, k, y, first, arm, store, mode)
    msg = net.read(torch.cat([h, 16 * ((r + 1.0e-9).sqrt() - math.sqrt(1.0e-9))], 2))
    if mode == "base":
        msg = msg * 0.0
    seq = first.long().cumsum(1).repeat_interleave(2, 1)
    y = torch.stack([x[:, :, 0], x[:, :, 1] + msg], 2).flatten(1, 2)
    dest = []
    with T.autocast(DEV, m.cfg):
        for i in range(3, 6):
            z, new = m.belief.mixers[i](m.belief.norms[i](y), c[i - 3], seq)
            y = y + z
            dest.append(M.Mamba3Carry(*[getattr(new, a).detach() for a in ["angle", "ssm", "k", "v"]]))
        pri = m.belief.final_norm(y[:, 1::2])
        feat = m.outcome.features(pri, None)
    return feat, (dest, store), msg


def epoch(m, net, data, arm, mode, epoch=0, opt=None, small=False):
    h, life, r, done, target = data
    ids = np.arange(len(h)) if opt is None else np.random.default_rng(epoch + 5401).permutation(len(h))
    bs = 12
    pred = []
    drift = []
    first = life != F.pad(life[:, :-1], (1, 0), value=-1)
    for i in range(0, len(ids) if not small else bs, bs):
        if i % 72 == 0:
            guard()
        k = ids[i : i + bs]
        state = (m.belief.initial(bs, DEV)[3:], None)
        output = []
        for t in range(0, 5000 if not small else 256, 128):
            sl = slice(t, t + 128)
            x = h[k, sl].to(DEV, dtype=torch.float32)
            rew = r[k, sl]
            feat, state, msg = forward(m, net, x, first[k, sl], target[k, sl], state, arm, mode)
            with T.autocast(DEV, m.cfg):
                a = m.outcome.reward_logp(feat, rew)
                b = F.logsigmoid(
                    m.outcome.cont_logit(feat, rew).float() * torch.where(done[k, sl], -1.0, 1.0)
                )
            if opt is not None:
                opt.zero_grad(set_to_none=True)
                loss = -(a + b).mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
                opt.step()
            output.append(torch.stack([a, b], 2).detach())
            drift.append((msg.detach().norm(dim=2) / x[:, :, 1].norm(dim=2).clamp_min(1.0e-6)).mean())
        pred.append(torch.cat(output, 1).cpu().numpy())
    return np.concatenate(pred), float(torch.stack(drift).mean())


def run(mode):
    setup()
    tic = time.monotonic()
    m = model("control", DEV)
    z = check()
    if mode == "extract":
        for g in [*range(37, 41), *range(28, 37)]:
            guard()
            extract(m, g)
        return
    data = dataset(m, 28, 37)
    dev = dataset(m, 37, 41)
    smoke = mode == "smoke"
    for arm in ["all"] if smoke else ["all", "none", "pooled"]:
        f = cache / f"inside_{arm}.npz"
        if f.exists() and not smoke:
            continue
        torch.manual_seed(53782)
        net = Correction().to(DEV)
        opt = torch.optim.AdamW(net.parameters(), lr=0.001, weight_decay=0.01)
        ls = []
        for e in range(1 if smoke else 3):
            q, drift = epoch(m, net, data, arm, "intact", e, opt, smoke)
            ls.append([float(-q[:, :, 0].mean()), float(-q[:, :, 1].mean()), drift])
            assert np.isfinite(q).all() and drift > 0
            print("trained", arm, e, ls[-1], round(time.monotonic() - tic, 2), flush=True)
        if smoke:
            return
        assert not any(p.grad is not None for p in m.parameters())
        out = {}
        with torch.no_grad():
            for key in ["intact", "cut", "deny", "base"] if arm == "all" else ["intact"]:
                out[key], change = epoch(m, net, dev, arm, key)
                print("judge", arm, key, -out[key].mean((0, 1)), change, flush=True)
        np.savez_compressed(f, **out, ls=ls)
        torch.save(net.state_dict(), cache / f"inside_{arm}.pt")
    files = {k: np.load(cache / f"inside_{k}.npz") for k in ("all", "none", "pooled")}
    d = {k: v["intact"] for k, v in files.items()}
    for q in ("base", "cut", "deny"):
        d[q] = files["all"][q]
    compare = {}
    for k, x in d.items():
        compare[k] = x.sum(-1)
        for how, func in [
            ("joint", lambda y: y.sum(-1)),
            ("reward", lambda y: y[:, :, 0]),
            ("cont", lambda y: y[:, :, 1]),
        ]:
            compare["all-" + k + "_" + how] = func(d["all"] - x)
    score(compare, "inside")
    raw = []
    for g in range(37, 41):
        o = np.load(cache / f"meta{g}.npz")
        use = o["valid"] & ~o["first"]
        q = np.load(cache / f"scores_{g}_control.npz")["control"]
        raw.append(q[use].reshape(24, 5000, 2))
    delta = np.concatenate(raw) - d["base"]
    z.update(
        rms=np.sqrt(np.mean(delta**2, axis=(0, 1))).tolist(),
        signed=delta.mean((0, 1)).tolist(),
        peak=torch.cuda.max_memory_allocated() / 2**30,
    )
    (R / "inside_check.json").write_text(json.dumps(z, indent=1) + "\n")


if __name__ == "__main__":
    run(sys.argv[1])
