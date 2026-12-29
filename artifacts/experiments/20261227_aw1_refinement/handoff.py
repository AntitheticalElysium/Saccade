"""Replay the study's actual actors, preserving the classifier while changing the handoff."""

import sys, time
from context import TR, E, J, DIR, ACTORS, torch, np, save
import panel as P
from policy import C
from stream import CONFIG
from contextlib import ExitStack
from unittest.mock import patch

TAKE = ("all_fresh", "keep_first", "keep_rest")
ENDS = ("native", "early", "empty", "open", "dense", "best", "shared")


def repeat(actor, f, seen, mem, queries):
    stream = iter(queries)
    with ExitStack() as stack:
        for layer in actor.asks.values():
            stack.enter_context(patch.object(layer, "pose", lambda *args: next(stream)))
        result = actor.decide(f, seen, mem)
    assert next(stream, None) is None
    return result.logits


def weighted(q, k, v, count, how):
    # Keep the true probability of choosing no memory. The first slot has
    # a zero value. Never pool before- and after-look questions.
    b = len(q)
    size = q.size(1)
    assert size == count * 32
    with torch.autocast(q.device.type, enabled=False):
        out = []
        for low in range(0, b, 8):
            u = slice(low, low + 8)
            z = q[u].float() @ k[u].float().mT
            p = z.softmax(-1)
            real = p[:, :, 1:]
            mass = real.sum(-1, keepdim=True)
            values = v[u].float()
            if how == "dense":
                value = p @ values
            elif how == "best":
                j = z[:, :, 1:].argmax(-1)
                value = mass * values.gather(1, (j + 1).unsqueeze(-1).expand(-1, -1, v.size(-1)))
            elif how == "shared":
                mean = real.unflatten(1, (count, 32)).mean(2)
                pooled = (mean @ values[:, 1:]) / mean.sum(-1, keepdim=True).clamp_min(1e-15)
                value = pooled.repeat_interleave(32, 1) * mass
            else:
                raise ValueError(how)
            out.append(value.to(v.dtype))
    return torch.cat(out)


def focus(actor, f, seen, mem, variant):
    with ExitStack() as stack:
        for r in actor.asks.values():

            def active(h, there, given, bulk, k, v, asked=None, r=r):
                assert asked is None
                q = r.pose(h, there, given, bulk).to(k.dtype)
                result = weighted(q, k, v, h.size(1), variant)
                return r.back(result.reshape(*h.shape[:3], -1))

            stack.enter_context(patch.object(r, "forward", active))
        return actor.decide(f, seen, mem).logits


def revise(actor, f, seen, mem, native):
    # A new pass covers the same sequence with its own causal history.
    # Retain the factual skip even for the all-fresh post-look condition.
    shape, method = CONFIG[actor.kind]
    assert shape in ("carry", "split")
    features, given, there = actor.seed(f, seen)
    prior, fresh = features.unbind(2)
    revised = native.plan + (fresh - prior)
    variants = dict(
        literal=revised,
        all_fresh=fresh,
        keep_first=torch.cat([revised[:, :, :1], fresh[:, :, 1:]], 2),
        keep_rest=torch.cat([fresh[:, :, :1], revised[:, :, 1:]], 2),
    )
    out = {}
    for key, x in variants.items():
        final = actor.stage(x, 4 if shape == "split" else 0, 8, True, seen, there, given, mem, {}, {})
        skip = native.plan if method == "residual" else final
        out[key] = actor.out(actor.norm(skip[:, :, 0] + actor.correct(final[:, :, 0]))).float()
    test = out.pop("literal")
    torch.testing.assert_close(test, native.logits, rtol=0, atol=1.0e-5)
    return out


def replay(actor, f, seen, mem):
    keep, free = [], []
    k, v, n = mem
    full = actor.decide(f, seen, mem, collect=keep)
    empty = actor.decide(f, seen, (k[:, :1].contiguous(), v[:, :1].contiguous(), n), collect=free)
    assert len(keep) == len(free) == (8 if actor.kind in ("carry", "carry_direct") else 4)
    out = dict(native=full.logits, early=full.early, empty=empty.logits)
    if actor.kind in ACTORS:
        test = repeat(actor, f, seen, mem, keep)
        torch.testing.assert_close(test, full.logits, rtol=0, atol=1.0e-5)
        out["open"] = repeat(actor, f, seen, mem, free)
        for how in ENDS[4:]:
            out[how] = focus(actor, f, seen, mem, how)
    if CONFIG[actor.kind][0] in ("carry", "split"):
        out.update(revise(actor, f, seen, mem, full))
    return out


def window(agents, m, cfg, w, st, a):
    f = m.denoiser.place.fields
    seen = E.Window(m, cfg, w, st, 0, int(a)).seen
    assert all(not seen.there[k].any() for k in f.NEXT)
    pre = C.Offers(agents["packed"], f, st, seen, torch.Generator(seen.row.device).manual_seed(int(a)))
    data = {}
    for name, actor in agents.items():
        if name in ACTORS + ("carry_direct", "split_skip"):
            out = replay(actor, f, seen, pre.for_motor(actor))
            for k, value in out.items():
                data[name + "-" + k] = value[0, P.SKIP :]
    matrix = torch.stack(list(data.values()), 1).cpu().numpy()
    assert np.isfinite(matrix).all()
    return matrix, list(data)


def check(data, labels, source, actual):
    err = {}
    for j, name in enumerate(source):
        if name + "-native" not in labels:
            continue
        z = np.stack([data[:, labels.index(name + "-" + k)] for k in ENDS[:3]], 1)
        t = actual[:, j]
        err[name] = float(np.max(np.abs(z - t)))
        assert err[name] < 0.035 and float(np.mean(abs(z - t))) < 0.0005, err
    assert set(err) >= set(ACTORS)
    return err


@torch.no_grad()
def test():
    import dry, assay, check_assay

    dry.ref()
    dev = E.DEV = J.DEV = assay.pilot.dev = torch.device("cpu")
    m, cfg = dry.sample(2)
    m.eval().requires_grad_(False)
    m.denoiser.record_read.register_forward_pre_hook(lambda mod, args: (args[0].float(),))
    nets = check_assay.actors(m, cfg, dev)
    slot, ep, sites = next(g for g in assay.selected(cfg, "train", 18) if len(g[2]) == 2)
    obs, st, _, _ = assay.extract(m, cfg, ep, 0, sites)
    actual = P.predict(nets, m, cfg, obs, st, 64)
    z, labels = window(nets, m, cfg, obs, st, 64)
    err = check(z, labels, list(nets), actual)
    after = P.predict(nets, m, cfg, obs, st, 64)
    np.testing.assert_array_equal(actual, after)
    checks = {}
    for name in nets:
        score = lambda k: z[:, labels.index(name + "-" + k)]
        metrics = {
            key.split("-")[1]: float(np.abs(z[:, i] - score("native")).max())
            for i, key in enumerate(labels)
            if key.startswith(name + "-")
        }
        assert metrics["dense"] < 0.005
        assert metrics["open"] == 0  # the untrained query's state projections start at zero
        for cond in ("shared", "best", "empty") + (TAKE if name in ("split", "carry") else ()):
            assert metrics[cond] > 0
        checks[name] = metrics
    # A tiny known example gives the exact desired result, including the null.
    q = torch.zeros(1, 64, 2)
    q[:, :32, 0] = 1.0
    q[:, 32:, 1] = 1.0
    k = torch.tensor([[[0.0, 0.0], [5.0, -5.0], [-5.0, 5.0]]])
    v = torch.tensor([[[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]])
    true = (q @ k.mT).softmax(-1)
    for how in ("dense", "shared", "best"):
        x = weighted(q, k, v, 2, how)
        torch.testing.assert_close(x.sum(-1), 1 - true[:, :, 0])
        assert x[0, 0, 0] > 0.99 and x[0, 32, 1] > 0.99
    # Give the disposable policies a content-dependent request. The
    # identical open-loop intervention must now be able to move the action.
    for actor in nets.values():
        for layer in actor.asks.values():
            layer.question.wish.weight.normal_(0, 0.012)
            layer.question.lean.weight.normal_(0, 0.008)
    positive, order = window(nets, m, cfg, obs, st, 64)
    assert order == labels
    effect = {}
    for name in nets:
        difference = positive[:, labels.index(name + "-native")] - positive[:, labels.index(name + "-open")]
        effect[name] = float(abs(difference).max())
        assert effect[name] > 0.001
    assert not torch.cuda.is_initialized()
    save("handoff_fixture", dict(errors=err, sensitivity=checks, active_query_control=effect))
    print(effect)
    print(checks, flush=True)


@torch.no_grad()
def run(tag, n=144, count=8, m=48):
    assert 0 < m <= n
    cfg, net, nets, ck = P.read(tag)
    source = DIR / tag / f"panel_{n}_{count}"
    dest = DIR / tag / f"handoff_{n}_{m}"
    dest.mkdir(exist_ok=True)
    ids = np.linspace(0, 143, n, dtype=int)[np.linspace(0, n - 1, m, dtype=int)]
    worlds = E.games(cfg)
    tic = time.monotonic()
    with TR.autocast(torch.device("cuda"), cfg):
        for j, i in enumerate(ids):
            path = dest / f"{i:03d}.npz"
            if path.exists():
                continue
            with np.load(source / path.name) as obj:
                sel = np.r_[
                    0 : P.LENGTH - P.SKIP, (count - 1) * (P.LENGTH - P.SKIP) : count * (P.LENGTH - P.SKIP)
                ]
                ground = {k: obj[k][sel] for k in ("action", "prob", "keep", "need", "t")}
                target = obj["agent"][sel]
                expect = list(obj["arms"])
                key = str(obj["parent"])
            assert expect == list(nets)
            w, store = E.lived(net, cfg, worlds[i], int(i))
            store.rekey(net.denoiser.place.fields, store.t)
            offsets = P.windows(w["c"]["first"].shape[1], int(i), count)[[0, -1]]
            np.testing.assert_array_equal(ground["t"], (offsets[:, None] + np.arange(P.SKIP, P.LENGTH)).flatten())
            pair = [window(nets, net, cfg, w, store, a) for a in offsets]
            assert pair[0][1] == pair[1][1]
            scored = np.concatenate([z[0] for z in pair])
            cols = pair[0][1]
            err = check(scored, cols, expect, target)
            with path.with_suffix(".tmp").open("wb") as o:
                np.savez_compressed(
                    o, values=scored, labels=cols, parent=key, id=i, gap=max(err.values()), **ground
                )
            print(
                j + 1, "of", m, "world", i, "err", max(err.values()), round(time.monotonic() - tic, 2), flush=True
            )
            path.with_suffix(".tmp").replace(path)
            del w, store


if __name__ == "__main__":
    if sys.argv[1] == "test":
        test()
    else:
        TR.pin_kernels()
        torch.cuda.set_per_process_memory_fraction(0.84)
        run(sys.argv[1], *map(int, sys.argv[2:]))
