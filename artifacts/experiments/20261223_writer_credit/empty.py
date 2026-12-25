"""How much of the writer's gradient in AP1.5's own training was rounding noise from empty memories? (PLAN.md, 1) At a checkpoint, the next updates' chunks
exactly as the run drew them (its streams, states and store; uniform looks), each backward twice: the canonical read, and the read that divides only where there is
something to divide. Same forward, same draws.
    python empty.py CHECKPOINT UPDATES STEPS      # from the repository root, GPU -> a line per update, then empty.json"""
import json, math, os, sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, os.getcwd())
from saccade import data as D, model as M, train as T

dev = torch.device("cuda")
canonical = M.Association.forward


def fixed(self, x, c, first=None, fresh=None):
    with torch.autocast(x.device.type, enabled=False):
        p, a = x[:, ::2].float(), x[:, 1::2].float()
        h = self.norm(p)
        table, c = self.scan(c, self.key(self.norm(a)).softmax(-1), self.value(p).softmax(-1), first, fresh)
        r = (table * self.query(h).softmax(-1)[..., None]).sum(2)
        n = r.sum(-1, keepdim=True)
        r = torch.where(n > 1e-10, r / n.clamp_min(1e-10), 0.)           # the only change: an empty memory sends no gradient
        p = p + self.read(torch.cat([h, math.sqrt(r.shape[-1]) * ((r + 1e-9).sqrt() - math.sqrt(1e-9))], -1))
        return torch.stack([p, a], 2).flatten(1, 2).to(x.dtype), c


def main():
    path, updates, S = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    T.pin_kernels()
    ck = torch.load(path, map_location="cpu", mmap=True, weights_only=False)
    cfg = ck["cfg"]
    d, P = cfg["data"], cfg["data"]["context_prefix"]
    model = M.M0(cfg).to(dev)
    model.load_state_dict(ck["model"])
    model.denoiser.checkpoint, assoc = True, model.belief.association
    eps = D.load_split(cfg)["train"]
    streams = D.Streams(eps, d["streams"], P, seed=ck["world_seed"], sensor=cfg["memory"]["sensor"], corpora=d["corpora"])
    streams.load_state(ck["streams"])
    put = lambda z: z.to(dev)
    carry = tuple(type(c)(*(put(getattr(c, f.name)) for f in M.fields(c))) for c in ck["carry"])
    cache, record = put(ck["cache"]), put(ck["record"])
    longest = max(sum(eps[i].T + 1 for i in w) for w in D.worlds(eps))
    place = model.denoiser.place.store(d["streams"], longest + P + max(d["chunk_steps"]), dev, blank=P)
    place.load(ck["place"])
    names = [n for n, _ in assoc.named_parameters()]
    out = []
    for u in range(updates):
        chunk = streams.next(S)
        place.room(S, P)
        update, grads = ck["state"]["update"] + u, {}
        total = {k: [torch.zeros_like(q) for q in assoc.parameters()] for k in ("canonical", "fixed")}
        fresh = int((chunk["first"][:, P:] & (chunk["world"][:, P:] != chunk["world"][:, P - 1:-1])).sum())
        boot = T.bootstrap_rows(cfg, ck["world_seed"], update)
        for rows in np.array_split(np.arange(d["streams"]), 8):
            for k, f in (("fixed", fixed), ("canonical", canonical)):
                M.Association.forward = f
                torch.manual_seed(1000 * u + int(rows[0]))
                terms, new, c2, r2 = T.p1_losses(model, D.select(chunk, rows), M.carry_rows(carry, rows), cache[rows], cfg, boot[rows], update, record[rows],
                                                 place.lanes(slice(rows[0], rows[-1] + 1)))
                loss = sum(q / s for q, s in zip(T.groups(terms).values(), model.harmoniser.log_sigma.exp())) / 8
                loss.backward()
                for t, q in zip(total[k], assoc.parameters()):
                    t += q.grad
                model.zero_grad(set_to_none=True)
                grads[k] = float(loss)
            M.carry_put(carry, rows, new)
            cache[rows], record[rows] = c2, r2
            del terms, new, loss
        place.t += S
        line = {n.split(".weight")[0]: [float(a.norm()), float((b - a).norm() / a.norm())] for n, a, b in zip(names, total["fixed"], total["canonical"]) if n.endswith("weight")}
        out.append({"new worlds": fresh, "same loss": grads["fixed"] == grads["canonical"], "gradient, and the canonical one's relative error": line})
        print(update, "new worlds", fresh, "same loss" if out[-1]["same loss"] else "LOSS DIFFERS", {k: f"{v[0]:.1e} off {v[1]:.1%}" for k, v in line.items()}, flush=True)
    p = Path(__file__).with_name("empty.json")
    res = json.loads(p.read_text()) if p.exists() else {}
    res[f"{Path(path).stem}, {S} steps"] = out
    p.write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
