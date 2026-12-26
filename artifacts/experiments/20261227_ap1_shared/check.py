"""Action/outcome binding, temporal order, statistics and operator agreement."""

from base import TR, M, D, FAST, HERE, torch, configuration, install
import numpy as np, json, sys


def binding(m, dev):
    place = m.denoiser.place
    f = place.fields
    f.join(2560000)
    assert all(f.on) and list(f.moments)[-1] == "executed"
    B, P, T = 2, 8, 96
    first = torch.zeros(B, T + P, dtype=torch.bool, device=dev)
    first[:, P] = True
    first[0, 25] = True
    first[1, 72] = True
    valid = torch.ones_like(first)
    valid[:, :P] = False
    at = torch.arange(T + P, device=dev).expand(B, -1)
    a = (at + 1) % place.actions
    prev = a.roll(1, 1).masked_fill(first, -1)
    reward = ((at % 3) / 10.0).masked_fill(first, 0.0)
    c = dict(
        first=first,
        prev_action=prev,
        position=torch.stack([at, at], -1),
        ts=at,
        reward=reward,
        terminated=first.roll(-1, 1),
        valid=valid,
        world=torch.ones_like(at),
        episode=first.long().cumsum(1),
    )
    obs = M.Percept(
        torch.randn(B, T, 81, 16, device=dev),
        torch.randn(B, T, 9, 64, device=dev),
        torch.randn(B, T, 8, device=dev),
        torch.ones(B, T, 2, dtype=torch.long, device=dev),
    )
    h = torch.randn(B, T, 256, device=dev)
    sr = torch.randn(B, T, f.moments["surprised"], device=dev)
    store = place.store(B, 160, dev, blank=P)
    full, mask = place.organs(obs, c, P, h, sr)
    for lo, hi in [(0, 64), (64, T)]:
        sl = slice(lo, hi)
        seg = {n: q[:, lo : P + hi] for n, q in c.items()}
        if lo:
            place.settle(store, seg, P, sr[:, lo])
        pr = M.Percept(*(z[:, sl] for z in (*obs.parts(), obs.fix)))
        place.run(store, pr, seg, P, h[:, sl], sr[:, sl], reads=False)
        store.t += hi - lo
        _, v = store.split(f, slice(store.t - 1, store.t))
        assert not v["executed"].any()
    v, k = store.split(f, slice(P, P + T))
    for name in f.moments:
        torch.testing.assert_close(k[name], mask[name], rtol=0, atol=0)
        torch.testing.assert_close(v[name][k[name]], full[name].half()[mask[name]], rtol=0, atol=0)
    match = k["executed"]
    assert torch.equal(match, k["came"]) and torch.equal(match, k["surprised"])
    assert match[0, 63] and not match[1, 63] and not match[0, 16]
    assert torch.equal((v["executed"].argmax(-1) - 1)[match], a[:, P:][match])
    assert torch.equal((v["command"].argmax(-1) - 1), prev[:, P:])
    assert torch.equal(v["surprised"][:, :-1][match[:, :-1]], sr[:, 1:].half()[match[:, :-1]])
    before = {name: y.clone() for name, y in f.state_dict().items()}
    f.watching = True
    for name in full:
        f.observe(name, full[name], mask[name])
    for key, y in f.state_dict().items():
        torch.testing.assert_close(y, before[key], rtol=0, atol=0, equal_nan=True)
    f.publish()
    assert torch.isfinite(f.var_executed).all() and not f.watching
    assert torch.equal(f.mean_executed, full["executed"][match].float().mean(0))
    return {
        "entries": int(match.numel()),
        "settled": int(match.sum()),
        "boundary": [bool(q) for q in match[:, 63]],
        "unavailable": int((~match).sum()),
    }


def actual(dev):
    cfg = configuration(FAST)
    torch.manual_seed(1227)
    m = M.M0(cfg).to(dev)
    TR.set_location(m, cfg)
    print("binding", binding(m, dev), flush=True)
    if dev.type == "cpu":
        assert not hasattr(TR, "Watcher")
        with install(FAST + "+refresh"):
            assert TR.p1_losses
        return
    torch.cuda.set_per_process_memory_fraction(0.82)
    TR.pin_kernels()
    eps = [e for e in D.load_split(cfg)["train"] if e.world]
    data = D.Streams(eps, 2, 8, 1, cfg["memory"]["sensor"]).next(256)
    # Use nonzero learned gates from the pilot for a sensitive intervention.
    old = torch.load(
        HERE.parents[1] / "saccade_asking_craftax" / "p1_world1" / "ckpt_02.pt",
        map_location="cpu",
        mmap=True,
        weights_only=False,
    )["model"]
    init = m.state_dict()
    params = {k: v for k, v in old.items() if k in init and init[k].shape == v.shape}
    del init
    missed = m.load_state_dict(params, strict=False).missing_keys
    print("diagnostic only. untransferred fields", missed)
    assert all(("executed" in k or "recollection.view" in k) for k in missed)
    old = {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}
    m.train()
    m.denoiser.checkpoint = cfg["p1"]["activation_checkpointing"]

    def stimulus(n, tag, changed=False):
        m.load_state_dict(old)
        m.zero_grad(set_to_none=True)
        b, p = 2, 8
        d = {k: x[:, : n + p].copy() for k, x in data.items()}
        start = p + n // 2
        if changed:
            d["action"][0, start:] = (d["action"][0, start:] + 1) % 17
            d["prev_action"][0, start + 1 :] = d["action"][0, start:-1]
            d["reward"][0, start + 1 :] += 1
            d["frames"][0, start + 1 :] = 255 - d["frames"][0, start + 1 :]
        record = m.record.zero(b, dev)
        cache = torch.zeros(b, 9, 256, device=dev)
        st = m.denoiser.place.store(b, n + p, dev, blank=p)
        carry = m.belief.initial(b, dev)
        f = m.denoiser.place.fields
        f.watching = True
        mark = f.mean_look.clone()
        out = []

        def hook(module, args, y):
            out.append(tuple(v.detach().float().cpu() for v in y))

        h = m.denoiser.register_forward_hook(hook)
        aside = []
        torch.manual_seed(443)
        with install(tag):
            terms, *_ = TR.p1_losses(m, d, carry, cache, cfg, np.zeros(b, bool), 0, record, st, aside=aside)
            loss = m.harmoniser(TR.groups(terms)) + terms["noise"] + terms["movement"]
            loss.backward()
        h.remove()
        assert torch.equal(f.mean_look, mark)
        f.publish()
        assert not torch.equal(f.mean_look, mark)
        y = torch.cat([v.flatten(2) for v in out[0]], -1)
        bvec = aside[0]["before"]
        g = torch.cat([p.grad.flatten().float().cpu() for p in m.parameters() if p.grad is not None])
        assert g.isfinite().all() and y.isfinite().all() and g.norm() > 0
        return dict(y=y, b=bvec.cpu(), g=g, loss=float(loss.detach()), g1=float(terms["g1"].detach()))

    report = {}
    rel = lambda a, b: float((a - b).norm() / a.norm().clamp_min(1e-12))
    for n, tag in [(64, FAST), (256, FAST + "+refresh")]:
        base = stimulus(n, "base" if n == 64 else "refresh")
        fast = stimulus(n, tag)
        edited = stimulus(n, tag, True)
        unchanged = n // 2 + 1
        err = {
            k: float(
                abs(
                    fast[k][:, : unchanged + (8 if k == "y" else 0)] - edited[k][:, : unchanged + (8 if k == "y" else 0)]
                ).max()
            )
            for k in ["y", "b"]
        }
        positive = rel(fast["y"][:, 8 + unchanged :], edited["y"][:, 8 + unchanged :])
        rec = dict(
            n=n,
            early=err,
            later=positive,
            original_loss=base["loss"],
            new_loss=fast["loss"],
            output=rel(base["y"], fast["y"]),
            gradient=rel(base["g"], fast["g"]),
            peak=torch.cuda.max_memory_allocated() / 2**30,
        )
        report[str(n)] = rec
        print(rec, flush=True)
        (HERE / "checks.json").write_text(json.dumps(report, indent=1) + "\n")
        assert max(err.values()) < 0.00005 and positive > 0.05 and rec["output"] < 0.012 and rec["gradient"] < 0.08
        assert abs(fast["loss"] - base["loss"]) < 0.005 * max(1.0, abs(base["loss"]))


if __name__ == "__main__":
    actual(torch.device(sys.argv[1]))
