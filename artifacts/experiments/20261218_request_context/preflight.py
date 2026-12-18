"""Before fitting: gradients reach every weight of each arm (present and reinstated rehearsal), a forecast
cannot see anything after its legitimate evidence, a reader whose belief request is zero equals the same
reader without belief, and the fresh test worlds' cases are counted from scoring labels (no predictions)."""

import request_heads as RH
import data_dir as D
from reader import torch, np, T, DEV, base, data, device, memory, context, random_noise, predict
from cohorts import select
from layout import lane, inventory
import json


def census():
    out = {}
    for w in D.TEST:
        z = lane(*divmod(w, 24))
        d, k = inventory(z)
        for tag, rows in select(z, d, k, 11032029 + w).items():
            out[tag] = out.get(tag, 0) + len(rows)
    return out


def main():
    m = base()
    x = device(data(0))
    x.model = m
    real = np.where(x.allowed.any(1))[0]
    ts = real[[0, len(real) // 2, -1]]
    out = {"census_fresh_test": census()}
    for name in RH.CFG["arms"]:
        h = RH.build(name, 17)
        for role in (0, 2):
            f = memory(x, ts, role == 2)
            ctx = context(m, x, f.t, role == 0, 713)
            if role == 2:
                ctx["bp"] = x.bp[f.t, None].float()
            with T.autocast(DEV, m.cfg):
                h.inputs(f)
                p, _ = predict(m, ctx, f, h, random_noise(len(ts), 317))
            (p - x.p[f.t].float()).square().mean().backward()
        grads = {k: float(v.grad.norm()) for k, v in h.named_parameters()}
        assert all(g > 0 for g in grads.values()), (name, grads)
        out[name] = {"parameters": sum(v.numel() for v in h.parameters()), "min_grad": min(grads.values())}
    t = int(ts[1])
    with torch.no_grad():
        f = memory(x, [t], False)
        ns = random_noise(1, 282)
        a = RH.build("request_context", 18).eval()
        b = RH.build("no_belief", 18).eval()
        g = context(m, x, f.t, True, 582)

        def forecast(h):
            with T.autocast(DEV, m.cfg):
                h.inputs(f)
                return predict(m, context(m, x, f.t, True, 582), f, h, ns, steps=4)[0]

        # Same seed: shared modules start identical; with the belief query zeroed the readers must agree.
        a.belief_query[1].weight.zero_()
        a.belief_query[1].bias.zero_()
        out["zero_request_equals_no_belief"] = float((forecast(a) - forecast(b)).abs().max())
        assert out["zero_request_equals_no_belief"] == 0.0, out
        h = RH.build("request_context", 19).eval()
        factual = forecast(h)
        x.exposed[t + 1 :].fill_(0)
        x.p[t:].fill_(0)
        x.val[t - 4 :].fill_(0)
        x.cond[t - 4 :].fill_(1)
        x.bp[t + 1 :].fill_(-3.0)  # beliefs t-8..t-1 legitimately enter the recent window
        out["future"] = float((factual - forecast(h)).abs().max())
        assert out["future"] < 1e-3, out
        del g
    print(json.dumps(out, indent=1))
    (D.HERE / "preflight.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
