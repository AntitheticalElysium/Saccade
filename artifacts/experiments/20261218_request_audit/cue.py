"""Can the query at each depth discriminate the two encounters under reinstated beliefs?
One physical forward in float32 on CPU per model and noise-matched pair. No fitting.
"""

import json
import numpy as np
import torch
import evaluate as E
import reader as R
from pathlib import Path

ROOT = Path(__file__).resolve().parent
R.DEV = torch.device("cpu")
torch.set_num_threads(2)
torch.set_num_interop_threads(1)


def init():
    ck = torch.load(E.S.CK, map_location="cpu", mmap=True, weights_only=False)
    model = R.M.M0(ck["cfg"]).eval().requires_grad_(False)
    model.load_state_dict(ck["model"])
    nets = {}
    for seed in R.SEEDS:
        arm = "request_context_recall"
        weights = torch.load(E.RH.RUN / f"final{seed}.pt", weights_only=True, map_location="cpu")
        h = E.RH.build(arm, seed).requires_grad_(False).eval()
        h.load_state_dict(weights[arm])
        nets[seed] = h
    return model, nets


@torch.no_grad()
def check(w, m, nets):
    z = dict(np.load(E.RH.RUN / f"test_{w}.npz"))
    if "b_tag" not in z:
        return []
    take = z["b_tag"] == "matched"
    if not take.any():
        return []
    x = R.device(R.data(w))
    x.model = m
    t = z["b_t"][take]
    slots = z["b_slot"][take]
    rec = []
    for n in range(0, len(t), 2):
        ts = t[n : n + 2]
        f = R.memory(x, ts, True)
        key = int(slots[n])
        assert slots[n + 1] == key and x.prev[ts[0]] == x.prev[ts[1]]
        assert torch.equal(x.pos[ts[0]], x.pos[ts[1]])
        idx = torch.tensor([key, key + len(x.slots)])
        first = torch.where(f.col == key)[0]
        src = f.evt[first]
        assert torch.equal(src, f.evt[f.col == idx[1]])
        where = torch.stack([torch.where(src == i)[0][0] for i in ts])
        true = x.bp[ts]
        ctx = R.context(m, x, f.t, False, 0)
        ctx["bp"] = true[:, None]
        eps = tuple(e.repeat(2, 1, *([1] * (e.ndim - 2))) for e in R.random_noise(1, 123701 + w * 100 + n))

        def unit(x):
            return torch.nn.functional.normalize(x.float().flatten(1), dim=1)

        def identity(k):
            v = unit(k)
            sim = v[where] @ v.T
            return int(torch.equal(sim.argmax(1), where))

        exact = identity(x.bp[src])
        trans = identity(m.belief.memory(x.bp[src]))
        for seed, h in nets.items():
            logs = []

            def capture(module, inp, out):
                logs.append(out[:, key].view(2, 4, -1))

            handles = [h.query.register_forward_hook(capture), h.belief_query.register_forward_hook(capture)]
            h.inputs(f)
            k = f.ck[first].view(len(src), 4, -1)
            ks = f.keys[first].view(len(src), 4, -1)
            kpass = identity(k)
            R.predict(m, ctx, f, h, eps, steps=1)
            for handle in handles:
                handle.remove()
            assert len(logs) == 8
            for layer in range(4):
                q, uq = logs[2 * layer : 2 * layer + 2]
                direct = (uq[:, None] * k[None]).sum(-1) / np.sqrt(8)
                total = direct + (q[:, None] * ks[None]).sum(-1) / 4
                W = f.heads[layer][0].view(2, -1, 4)[:, first]
                for label, z0 in [("context", direct), ("combined", total), ("mass", W)]:
                    dif = z0[:, where[0]] - z0[:, where[1]]
                    df = dif.mean(-1)
                    rec.append(
                        dict(
                            w=w,
                            pair=n // 2,
                            fit=seed,
                            depth=layer,
                            term=label,
                            bp_unique=exact,
                            projected=trans,
                            key_unique=kpass,
                            delta=float(df[0] - df[1]),
                            both=int(df[0] > 0 and df[1] < 0),
                            favor_correct_assignment=int(df[0] > df[1]),
                            contrast=float((df[0] + df[1]).abs() / 2),
                            value_change=float((df[0] - df[1]).abs()),
                        )
                    )
    return rec


if __name__ == "__main__":
    m, nets = init()
    out = []
    for w in range(216, 312):
        out.extend(check(w, m, nets))
        if (w + 1) % 8 == 0:
            print(w, len(out), flush=True)
    assert len(out) == 286 * 2 * 4 * 3
    (ROOT / "run" / "query.json").write_text(json.dumps(out) + "\n")
    result = {}
    for term in ["context", "combined", "mass"]:
        for depth in range(4):
            group = [r for r in out if r["term"] == term and r["depth"] == depth]
            result[term + str(depth)] = dict(
                count=len(group), **{k: np.mean([r[k] for r in group]) for k in list(group[0])[5:]}
            )
    (ROOT / "cue.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result["context0"], result["combined3"], result["mass3"])
