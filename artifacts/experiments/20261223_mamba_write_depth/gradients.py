"""Who teaches Mamba's memory? (PLAN.md, 3) On AP1.5's own persistent training streams, the gradient each loss group sends, with its own weight in the
total, to each part of the association.      python gradients.py        # from the repository root, GPU -> OUT/gradients.json"""
import gc, json, os, sys

import numpy as np
import torch

sys.path.insert(0, os.getcwd())
from saccade import data as D, model as M, train as T

from extract import OUT

dev, PARTS, ORDER = torch.device("cuda"), ("value", "key", "query", "read"), ("G2", "G3", "G4", "all")


def main():
    res = {}
    for name in ("01", "04", "10"):
        ck = torch.load(f"artifacts/saccade_ap15/p1_world1/ckpt_{name}.pt", map_location="cpu", mmap=True, weights_only=False)
        cfg, P = ck["cfg"], ck["cfg"]["data"]["context_prefix"]
        model = M.M0(cfg).to(dev)
        T.set_location(model, cfg)
        model.load_state_dict(ck["model"])
        model.denoiser.checkpoint = True
        eps = [e for e in D.load_split(cfg)["monitor"] if e.world][:9 * 40]
        streams = D.Streams(eps, 2, P, seed=3, sensor=cfg["memory"]["sensor"])
        params = {k: [p for n, p in model.belief.association.named_parameters() if n.startswith(k)] for k in PARTS}
        carry, cache, record = model.belief.initial(2, dev), torch.zeros(2, P + 1, 256, device=dev), model.record.zero(2, dev)
        place, sums = model.denoiser.place.store(2, 2700 + P + 64, dev, blank=P), []
        sigma, rows = model.harmoniser.log_sigma.exp(), np.arange(2)
        for i in range(72):                                              # 4,608 steps of two streams of worlds, the memory filling
            chunk = streams.next(64)
            place.room(64, P)
            torch.manual_seed(i)
            grad = i >= 12                                               # read once there is a past
            with torch.set_grad_enabled(grad):
                terms, new, cache, record = T.p1_losses(model, chunk, M.carry_rows(carry, rows), cache, cfg, np.zeros(2, bool), 0, record, place)
                groups = T.groups(terms)
            with torch.no_grad():
                M.carry_put(carry, rows, new)                            # as the trainer: no graph crosses a chunk
            place.t += 64
            if grad:
                row, own = {}, [p for v in params.values() for p in v]
                for g in ORDER:
                    if g == "all":                                       # the whole total, as the trainer: only a full pass frees every graph
                        sum(q / sigma[j] for j, q in enumerate(groups.values())).backward()
                        q = [p.grad for p in own]
                    else:
                        q = torch.autograd.grad(groups[g] / sigma[list(groups).index(g)], own, retain_graph=True, allow_unused=True)
                    flat, a = [torch.zeros_like(p) if t is None else t for t, p in zip(q, own)], 0
                    for k, v in params.items():
                        row[g, k] = torch.cat([t.flatten() for t in flat[a:a + len(v)]]).float().cpu()
                        a += len(v)
                for k in params:
                    row["G1", k] = row["all", k] - row["G2", k] - row["G3", k] - row["G4", k]      # the picture's, by difference
                model.zero_grad(set_to_none=True)
                sums.append(row)
            terms = groups = new = q = flat = None
            gc.collect()
        out = {}
        for k in PARTS:
            g = {q: torch.stack([r[q, k] for r in sums]) for q in ("G1", "G2", "G3", "G4")}
            mean = {q: v.mean(0) for q, v in g.items()}                  # what the optimiser follows: the direction that lasts
            both = mean["G3"] + mean["G4"]
            cos = lambda a, b: float((a @ b) / (a.norm() * b.norm()).clamp(min=1e-20))
            half = lambda v: cos(v[::2].mean(0), v[1::2].mean(0))        # does a loss agree with itself from one half of the chunks to the other?
            total = sum(mean.values())
            out[k] = {"size per chunk": {q: float(v.norm(dim=1).mean()) for q, v in g.items()}, "size of the mean": {q: float(v.norm()) for q, v in mean.items()},
                      "agrees with itself": {q: half(v) for q, v in g.items()}, "picture against outcomes": cos(mean["G1"], both), "G3 against G4": cos(mean["G3"], mean["G4"]),
                      "the sum follows": {"G1": cos(total, mean["G1"]), "G2": cos(total, mean["G2"]), "outcomes": cos(total, both)}}
        res[name] = out
        for k, v in out.items():
            print(name, k, json.dumps({a: ({q: float(f"{x:.3g}") for q, x in b.items()} if isinstance(b, dict) else round(b, 3)) for a, b in v.items()}), flush=True)
        del model, place, carry, cache, record, sums
        torch.cuda.empty_cache()
    (OUT / "gradients.json").write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
