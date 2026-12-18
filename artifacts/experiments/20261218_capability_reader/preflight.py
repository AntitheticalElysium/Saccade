"""Before fitting: gradients reach every weight of each arm, and a forecast cannot see anything after its
legitimate evidence (Phase 2 preflight.py's future test, extended to the stored beliefs)."""

import heads as Hd
from reader import torch, np, T, DEV, base, data, device, memory, context, random_noise, predict
import json


def main():
    m = base()
    x = device(data(0))
    x.model = m
    real = np.where(x.allowed.any(1))[0]
    ts = real[[0, len(real) // 2, -1]]
    out = {}
    for name in Hd.CFG["arms"]:
        h = Hd.build(name, 17)
        f = memory(x, ts, False)
        ctx = context(m, x, f.t, True, 713)
        with T.autocast(DEV, m.cfg):
            h.inputs(f, Hd.query_context(x, f.t, "present"))
            p, _ = predict(m, ctx, f, h, random_noise(len(ts), 317))
        (p - x.p[f.t].float()).square().mean().backward()
        grads = {k: float(v.grad.norm()) for k, v in h.named_parameters()}
        assert all(g > 0 for g in grads.values()), (name, grads)
        out[name] = {"parameters": sum(v.numel() for v in h.parameters()), "min_grad": min(grads.values())}
    # Future invariance with the full reader: change everything after the legitimate evidence.
    t = int(ts[1])
    h = Hd.build("capable", 18).eval()
    with torch.no_grad():
        f = memory(x, [t], False)
        ns = random_noise(1, 282)

        def forecast():
            g = context(m, x, f.t, True, 582)
            with T.autocast(DEV, m.cfg):
                h.inputs(f, Hd.query_context(x, f.t, "present"))
                return predict(m, g, f, h, ns, steps=4)[0]

        factual = forecast()
        x.exposed[t + 1 :].fill_(0)
        x.p[t:].fill_(0)
        x.val[t - 4 :].fill_(0)
        x.cond[t - 4 :].fill_(1)
        # Beliefs at t-8..t-1 legitimately enter the denoiser's recent window (Phase 2 reader.context).
        x.bp[t + 1 :].fill_(-3.0)
        out["future"] = float((factual - forecast()).abs().max())
        assert out["future"] < 1e-3, out
    print(json.dumps(out, indent=1))
    (Hd.HERE / "preflight.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
