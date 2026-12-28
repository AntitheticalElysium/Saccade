"""Sample the carry immediately after the observation. No future command enters any sampled state."""

import inspect, sys, time, json
from unittest.mock import patch

import torch
import numpy as np
from native import M, TR, D, OUT, PICK, GROUPS, network, project, record, processor, sha, Path


def instrument(net):
    probes = {}
    history = {}
    before, initial = [], []
    rng = torch.Generator().manual_seed(1973)
    for i, m in enumerate(net.belief.mixers):
        c = m.core
        assert c.d_state == c.headdim == 64 and c.nheads == 4
        U, V = (torch.randn(c.nheads, 64, z, generator=rng) / 8 for z in [12, 4])
        probes[m] = (U, V)
        history[m] = []

    def reduce(m, matrix, theta):
        # matrix n,h,time,d,d. Left and right random projections are fixed across mazes.
        U, V = probes[m]
        turn = theta.unsqueeze(-2)
        a = turn.shape[-1] * 2
        rotated = M.rope(V.mT[None, :, None, :, :a].expand(*theta.shape[:-1], 4, a), turn)
        ref = torch.cat([rotated, V.mT[None, :, None, :, a:].expand(*theta.shape[:-1], 4, 64 - a)], -1)
        y = (U.mT[None, :, None] @ matrix) @ ref.mT
        return y.transpose(1, 2).flatten(2), torch.cat((theta.cos(), theta.sin()), -1).transpose(
            1, 2
        ).flatten(2)

    def sample(m, i, w, scale, x0, k0, state, decay, angle):
        # x0,k0 are [B,H,T,D]. The diagonal term is included once.
        at = torch.arange(14, scale.shape[-1] + 14, 16)
        at = at[at < scale.shape[-1]]
        if len(at):
            w0 = (w * scale)[:, :, at]
            mat = (x0.mT[:, :, None] * w0[:, :, :, None, :]) @ k0[:, :, None]
            mat += decay[:, :, at, None, None] * state[:, :, None]
            theta = angle[:, i + at].transpose(1, 2)
            zm, za = reduce(m, mat, theta)
            history[m].append((zm[0].clone(), za[0].clone()))

    txt = (
        inspect.getsource(processor.cpu)
        .replace(".bfloat16().float()", ".float()")
        .replace(
            "(b + h)[:, :, None, :] - torch.diag_embed(h)",
            "b[:, :, None, :] + (h[:, :, None, :] - torch.diag_embed(h))",
        )
    )
    point = "        y = (scale * weight * (q0 @ k0.mT))"
    assert txt.count(point) == 1
    txt = txt.replace(point, "        sample(self,i,weight,scale,x0,k0,state,decay,angle)\n" + point)
    ns = dict(processor.cpu.__globals__, sample=sample)
    exec(txt, ns)

    def norm_hook(_, args):
        before.append(args[0][0].clone())

    def mixer_hook(_, args):
        carry = args[1]
        initial.append([getattr(carry, k)[0].clone() for k in ("angle", "ssm", "k", "v")])

    def reset():
        before.clear()
        initial.clear()
        for l in history.values():
            l.clear()

    def values():
        s, p = [torch.cat([torch.cat([item[j] for item in v]) for v in history.values()], -1) for j in (0, 1)]
        assert s.shape == (125, 1152) and len(initial) == 16
        q = dict(
            sketch=s,
            phase=p,
            top=torch.cat(before),
            **{k: torch.stack(v) for k, v in zip(("angle", "ssm", "k", "v"), zip(*initial))},
        )
        return q

    return ns["cpu"], norm_hook, mixer_hook, reset, values, reduce


@torch.no_grad()
def run(which):
    k = 2
    dst = OUT / "inner2"
    dst.mkdir(exist_ok=True)
    net, cfg, details = network(2)
    ref = json.loads((OUT / "native2" / "identity.json").read_text())
    assert all(details[k] == v for k, v in ref.items() if k != "script")
    hooked, nh, mh, reset, values, reduce = instrument(net)
    ids = [10] if which == "test" else sum(GROUPS.values(), [])
    tic = time.monotonic()
    for g in ids:
        for j in range(1 if which == "test" else 24):
            fn = dst / f"{g}-{j}.npz"
            if fn.exists() and which != "test":
                continue
            c = record(g, j)
            q, e, *_ = project(net, c)
            b = net.belief
            reset()
            h = b.norms[-1].register_forward_pre_hook(nh)
            u = b.mixers[-1].register_forward_pre_hook(mh)
            with patch.object(M.FunctionalMamba3, "forward", hooked):
                pred, corr, st = TR.live(net, cfg, c, q, e, None)
            h.remove()
            u.remove()
            dev = values()
            with np.load(OUT / f"native2/{g}-{j}.npz") as native:
                assert np.array_equal(corr[0, PICK].numpy(), native["belief"])
            check = {}
            if j == 0:
                # Run each actual mixer with the actual input, stopping before the command at t=7.
                code = b.tokens(e, *(c[k] for k in ("reward", "terminated", "action", "felt")))[:, :16]
                state = b.initial(1, "cpu")
                past = b.recollection.past(st, t=8)
                direct = []
                for l, (norm, m, c0) in enumerate(zip(b.norms, b.mixers, state)):
                    if l in b.recollection.layers:
                        code = b.recollection(code, past, c["first"][:, :8], b.recollection.layers.index(l))
                    y, cs = m(norm(code[:, :15]), c0)
                    direct.append(reduce(m, cs.ssm[:, :, None], cs.angle[:, :, None])[0])
                    code = code + m(norm(code), c0)[0]
                gap = float((torch.cat(direct, -1)[0, 0] - dev["sketch"][0]).abs().max())
                assert gap < 5e-5, gap
                check["stop_gap"] = gap
            x = dev["top"]
            b6, ym = b.mixers[-1], b.norms[-1]
            at = 128 * 6
            st = M.Mamba3Carry(*(dev[k][6:7] for k in ("angle", "ssm", "k", "v")))
            y = x[None, at : at + 128]
            out = b.final_norm(y + b6(ym(y), st)[0])
            discrepancy = float((out[:, ::2] - corr[:, at // 2 : at // 2 + 64]).abs().max())
            assert discrepancy < 5e-5
            check["replay"] = discrepancy
            if which == "test" or j % 6 == 5:
                print(g, j, check, round(time.monotonic() - tic, 2), flush=True)
            if which != "test":
                with fn.with_suffix(".part").open("wb") as stream:
                    np.savez(
                        stream,
                        **{k: (v.half() if k == "top" else v).numpy() for k, v in dev.items()},
                        summary=json.dumps(check),
                    )
                fn.with_suffix(".part").replace(fn)
        D.shard.cache_clear()


if __name__ == "__main__":
    run(sys.argv[1])
