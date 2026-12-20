"""Causality, usable gradients, sanity targets, matched data masks and restart checks before running."""

from net import *
from views import Tap, WorldPacket
from continue_world import Continuation, tagged, targets, move
import sys, gc


def synthetic():
    torch.manual_seed(91921)
    m, ck = world()
    del ck
    m.eval()
    den = m.denoiser
    b, n = 3, 13
    pre = tensor(1 + np.random.default_rng(848).integers(7, size=(b, n, 2)))
    pos = torch.zeros(b, n, 2, device=DEV, dtype=torch.long)
    pos[:, :, 0] = torch.arange(n, device=DEV)
    ep = torch.ones(b, n, dtype=torch.long, device=DEV)
    ep[0, 5:] = 2
    valid = torch.ones_like(ep, dtype=torch.bool)
    act = torch.randint(17, (b, n), device=DEV)
    code = torch.full_like(act, M.shortcut_code(7, 3, 8))
    prior = torch.randn(b, n, 256, device=DEV)
    corr = torch.randn_like(prior)
    vis = tuple(torch.randn(b, n, *k, device=DEV) for k in ((81, 16), (9, 64), (8,)))

    def get(parts, cmd, fix):
        with torch.no_grad(), Tap(m) as tap:
            out = den(parts, code, cmd, m.belief.memory(prior), fix, ep, valid, pos=pos)
        return WorldPacket(den, tap.cached, tap.condition, ep, valid, prior, corr), out

    old, out = get(vis, act, pre)
    t = torch.full((b,), 8, dtype=torch.long, device=DEV)
    rows = torch.arange(b, device=DEV)
    pkg = old.subset((rows, t))
    pr, po, phys, focus, bp, bc = pkg
    small = Motor("prior").to(DEV)
    full = Motor("post").to(DEV)
    revise = Motor("revise").to(DEV)
    revise.load_state_dict(small.state_dict(), strict=False)
    # Force conditioning to be active at all layers, including the required temporal rotation.
    for net in (full,):
        for block in net.stream.layers:
            nn.init.normal_(block.mod.weight, std=0.005)

    def evaluate(tab):
        pkg = tab.subset((rows, t))
        return small(*pkg)[1], full(*pkg)[1], revise(*pkg)[1]

    with torch.no_grad():
        z = evaluate(old)
        assert torch.equal(z[0], z[2])
        changed = [v.clone() for v in vis]
        changed[1][:, 8] = torch.randn_like(vis[1][:, 8])
        f = pre.clone()
        f[:, 8] = 1
        new, o = get(tuple(changed), act, f)
        zz = evaluate(new)
        torch.testing.assert_close(z[0], zz[0], atol=0, rtol=0)
        assert (z[1] - zz[1]).abs().max() > 0.001
        inp = [v.clone() for v in vis]
        for v in inp:
            v[:, 9:] = 0
        cmd = act.clone()
        cmd[:, 9:] = 1
        post, _ = get(tuple(inp), cmd, pre)
        z2 = evaluate(post)
        for v, q in zip(z, z2):
            torch.testing.assert_close(v, q, rtol=0, atol=0)
        aa = [v.clone() for v in vis]
        for v in aa:
            v[:, :5] = 0
        earlier, _ = get(tuple(aa), act, pre)
        z3 = evaluate(earlier)
        torch.testing.assert_close(z[1][0], z3[1][0], atol=0, rtol=0)
        assert not torch.equal(z[1][1], z3[1][1])
        assert pr[3][2].shape[-1] == 475 and pr[3][2][1].sum() == 466
        assert po[7][2][1].sum() == 475
        # Branch parities with an explicit row-wise implementation.
        for j in (0, 3, 7):
            k, v, mask, *angle = po[j]
            layer = full.stream.layers[j]
            shape = full.stream.start[None].expand(b, -1)
            condition = F.silu(focus)
            got = full.stream.step(j, shape, condition, po[j])
            slow = []
            for r in range(b):
                allowed = slice(None) if mask is None else mask[r, 0, 0]
                pair = (k[r : r + 1, :, allowed], v[r : r + 1, :, allowed], None) + tuple(
                    u[r : r + 1] for u in angle
                )
                slow.append(full.stream.step(j, shape[r : r + 1], condition[r : r + 1], pair))
            torch.testing.assert_close(got, torch.cat(slow), atol=5.0e-5, rtol=1.0e-4)
    model = full
    opt = torch.optim.AdamW(model.parameters(), lr=0.0005, fused=True)
    goal = torch.tensor([1, 5, 8], device=DEV)
    vals = []
    for step in range(64):
        opt.zero_grad(set_to_none=True)
        _, result = model(*pkg)
        loss = F.cross_entropy(result[:, 0], goal)
        loss.backward()
        if step == 0:
            grads = [grad(l.attn.qkv) for l in model.stream.layers]
            assert min(grads) > 0 and all(p.grad is None for p in m.parameters())
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        vals.append(float(loss.detach()))
    assert vals[-1] < 0.1
    test = revise(*pkg)[1]
    test.square().mean().backward()
    assert grad(revise.correction) > 0
    report = dict(
        physical_count=count(full),
        revision_count=count(revise),
        current_crop_leak=float((z[0] - zz[0]).abs().max()),
        future_leak=0,
        past_reset_leak=0,
        prior_equal=True,
        post_crop_delta=float((z[1] - zz[1]).abs().max()),
        historical_delta=float((z[1][1] - z3[1][1]).abs().max()),
        before_loss=vals[0],
        after_loss=vals[-1],
        query_gradients=grads,
    )
    save("causal", report)
    print(report, flush=True)


def training(tag, sz, micro, mode):
    a = Continuation(tag, ["post", "prior", "revise"])
    if mode == "resume":
        assert a.step == 1
    else:
        assert a.step == 0
    if not a.step:
        c = copy.deepcopy(a.streams)
        x = tagged(c, sz)
        y, valid = targets(x, a.ann, a.P)
        off, exo, act = a.ann
        for row in range(a.bs):
            for time in range(sz):
                for d in range(8):
                    j = time + a.P
                    src = x["source"][row, j]
                    k = x["ts"][row, j] + d
                    expected = time + d < sz and k < c.eps[src].T and not exo[off[src] + k]
                    assert bool(valid[row, time, d]) == expected
        report = a.run_update(sz, 625, micro, True)
        print("first", report["seconds"], report["peak"], report["g1"], flush=True)
        a.checkpoint()
    if mode == "first":
        return
    report = a.run_update(sz, 625, micro, True)
    print("second", report["seconds"], report["peak"], report["g1"], flush=True)
    if mode == "resume":
        saved = json.loads((ROOT / (tag + "_repeat.json")).read_text())
        assert saved["fix"] == report["fix"]
        for k in ["g1", "reward", "cont", "tsp"]:
            assert abs(saved[k] - report[k]) < 1e-5, (k, saved[k], report[k])
        save(
            tag + "_resume",
            dict(
                look_equal=True,
                g1_error=abs(saved["g1"] - report["g1"]),
                motor_errors={k: abs(saved[k]["loss"][0] - report[k]["loss"][0]) for k in a.kinds},
            ),
        )
    else:
        save(tag + "_repeat", report)


if __name__ == "__main__":
    import copy

    setup()
    if sys.argv[1] == "causal":
        synthetic()
    else:
        training(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4])
