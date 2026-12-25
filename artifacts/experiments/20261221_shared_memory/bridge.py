"""Additional causal arms, historical training corpus and kernel comparison. Uses private processes."""

import study as S
from study import torch, F, DEV, setup, guard, R, P, I, O, np, cache, M
import prepare as prep
from pathlib import Path
import sys, time, gc, tempfile

ref = S.rows_read


def rows(q, k, value, first, state, mode, style="kernel"):
    if style == "kernel":
        return ref(q, k, value, first, state, mode, style)
    if state is None:
        state = k[:, :0], value[:, :0], first[:, :0]
    ks, vs, fs = [torch.cat([a, b], 1) for a, b in zip(state, (k, value, first))]
    t, L = q.size(1), ks.size(1)
    legal = torch.arange(L, device=DEV)[None, None, :] < torch.arange(L - t, L, device=DEV)[None, :, None] - 5
    life = fs.long().cumsum(1)
    prior = life[:, -t:, None] > life[:, None, :]
    legal = legal & ~prior if mode == "cut" else legal | prior
    z = q @ ks.transpose(1, 2)
    # All-masked rows must have zero value and gradient, not NaNs.
    w = z.masked_fill(~legal, -1.0e20).softmax(2) * legal
    return w @ vs, (ks.detach(), vs.detach(), fs.detach())


S.rows_read = rows


def olddata(m, tape):
    # Source worlds 0..3, 5..8, evaluated on 9..12. Preserve true world order.
    for g in range(13):
        if g == 4:
            continue
        guard()
        prep.capture(m, g)
    old = S.cache
    S.cache = tape
    a = S.dataset(m, 0, 4)
    b = S.dataset(m, 5, 9)
    d = S.dataset(m, 9, 13)
    S.cache = old
    for key in ("h", "l", "first", "r", "dead", "y", "act"):
        setattr(a, key, torch.cat([getattr(a, key), getattr(b, key)], 0))
    a.varied = np.concatenate([a.varied, b.varied])
    a.n = 192
    return a, d


def regrade(which):
    m = I.model("control", DEV)
    if which == "original":
        original = torch.load(
            P.parent / "saccade_ap1/p1_world1/ckpt_10.pt", mmap=True, map_location="cpu", weights_only=False
        )
        m.load_state_dict(original["model"])
    with tempfile.TemporaryDirectory(dir="/tmp", prefix="saccade-shared-") as tmp:
        prep.cache = Path(tmp)
        tr, dev = olddata(m, prep.cache)
    for name in ["percept+none", "percept", "percept+pooled"]:
        S.fit(m, tr, dev, name + "+" + which, 53782)


def inspect():
    import archive_heads as legacy

    tr = S.dataset(I.model("control", DEV), 37, 41)
    m = I.model("control", DEV)
    for tag in ("legacy", "legacy+bin", "legacy+only"):
        torch.manual_seed(53782)
        net = S.getnet(tag).to(DEV)
        idx = np.arange(12)
        net.start(m, tr, idx)
        opt = torch.optim.AdamW(net.parameters(), lr=0.001, weight_decay=0.01)
        for it in range(3):
            net.at = 4608
            ix = (idx, slice(4608, 4736))
            h = tr.h[ix].float().to(DEV)
            feat, state, msg, pri = S.prefix(
                m,
                net,
                h,
                tr.first[ix],
                tr.y[ix],
                tr.r[ix],
                tr.dead[ix],
                tr.act[ix],
                (m.belief.initial(12, DEV)[3:], None),
                "intact",
            )
            loss = -m.outcome.reward_logp(feat.float(), tr.r[ix]).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            if it > 0:
                assert net.block.v.weight.grad.abs().sum() > 0
            print(
                tag,
                it,
                float(loss.detach()),
                float(norm),
                float(msg.detach().norm()),
                torch.cuda.max_memory_allocated() / 2**30,
                flush=True,
            )
            del h, feat, msg, pri, state
        net.eval()
        with torch.no_grad():
            net.at = 4608
            hx = tr.h[ix].to(DEV, dtype=torch.float)
            u = (m, hx, tr.first[ix], tr.y[ix], tr.r[ix], tr.dead[ix], tr.act[ix], None, "intact")
            ans = net(*u)[1]
            net.keys[:, 4608:] = 0
            net.values[:, 4608:] = 0
            net.at = 4608
            alt = net(*u)[1]
            assert torch.equal(ans[:, 0], alt[:, 0]) and not torch.equal(ans, alt)
        del net, opt
        torch.cuda.empty_cache()


def fits(args):
    m = I.model("control", DEV)
    tr = S.dataset(m, 28, 37)
    dev = S.dataset(m, 37, 41)
    for arg in args:
        tag, k = arg.split(":")
        seed = int(k)
        S.fit(m, tr, dev, tag, seed)
        if tag.startswith("legacy"):
            net = S.getnet(tag).to(DEV).eval()
            net.load_state_dict(
                torch.load(S.path(tag, seed).with_suffix(".pt"), weights_only=True, map_location=DEV)
            )
            with torch.no_grad():
                z, amp = S.run_epoch(m, net, dev)
            S.save("usage_" + tag, dict(mean=[float(x) for x in torch.stack(net.log).mean(0)], norm=amp))
            np.testing.assert_allclose(
                z, np.load(S.path(tag, seed).with_suffix(".npz"))["intact"], rtol=0, atol=0.0001
            )
            del net


if __name__ == "__main__":
    setup()
    arg = sys.argv[1]
    if arg in ("original", "continued"):
        regrade(arg)
    elif arg == "smoke":
        inspect()
    else:
        fits(sys.argv[1:])
