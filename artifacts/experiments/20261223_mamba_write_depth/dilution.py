"""How much does the writer learn at each age of a world? (PLAN.md, 3, added after its first reading.) The memory is an average over all past writes, and
only those of the current chunk are credited: the lesson should shrink as chunk / past. AP1.5's own losses, worlds from their first step.
    python dilution.py        # from the repository root, GPU -> OUT/dilution.json"""
import gc, json, os, sys

import numpy as np
import torch

sys.path.insert(0, os.getcwd())
from saccade import data as D, model as M, train as T

from extract import OUT

dev = torch.device("cuda")


def main():
    res = {}
    for name in ("04", "10"):
        ck = torch.load(f"artifacts/saccade_ap15/p1_world1/ckpt_{name}.pt", map_location="cpu", mmap=True, weights_only=False)
        cfg, P, a = ck["cfg"], ck["cfg"]["data"]["context_prefix"], []
        model = M.M0(cfg).to(dev)
        T.set_location(model, cfg)
        model.load_state_dict(ck["model"])
        model.denoiser.checkpoint, assoc, rows = True, model.belief.association, np.arange(2)
        every = [e for e in D.load_split(cfg)["monitor"] if e.world]
        worlds = D.worlds(every)
        for w in range(0, 12, 2):
            eps = [every[i] for k in (w, w + 1) for i in worlds[k]]
            streams = D.Streams(eps, 2, P, seed=0, sensor=cfg["memory"]["sensor"])
            carry, cache, record = model.belief.initial(2, dev), torch.zeros(2, P + 1, 256, device=dev), model.record.zero(2, dev)
            place, line = model.denoiser.place.store(2, 2700 + P + 64, dev, blank=P), []
            for i in range(39):
                chunk = streams.next(64)
                place.room(64, P)
                torch.manual_seed(i)
                terms, new, cache, record = T.p1_losses(model, chunk, M.carry_rows(carry, rows), cache, cfg, np.zeros(2, bool), 0, record, place)
                sum(q / s for q, s in zip(T.groups(terms).values(), model.harmoniser.log_sigma.exp())).backward()
                with torch.no_grad():
                    M.carry_put(carry, rows, new)
                place.t += 64
                size = lambda k: float(sum(p.grad.square().sum() for n, p in assoc.named_parameters() if n.startswith(k)) ** 0.5)
                line.append([size(k) for k in ("value", "read")])
                model.zero_grad(set_to_none=True)
                terms = new = None
                gc.collect()
            a.append(line)
        a = np.array(a)                                                  # [pairs of worlds, chunks, (writer, reader)]
        age = 64 * np.arange(39) + 32
        slope = [float(np.polyfit(np.log(age[1:]), np.log(np.median(a[:, 1:, k], 0)), 1)[0]) for k in (0, 1)]
        res[name] = {"age": age.tolist(), "writer": np.median(a[..., 0], 0).tolist(), "reader": np.median(a[..., 1], 0).tolist(), "slope in log-log, writer": slope[0], "reader": slope[1]}
        share = np.median(a[..., 0], 0) / np.median(a[..., 0], 0).sum()
        print(f"checkpoint {name}: the writer's gradient falls as age^{slope[0]:.2f}, the reader's as age^{slope[1]:.2f}; the first 128 steps carry {100 * share[:2].sum():.0f}% of the writer's lesson, steps after 1,280 {100 * share[20:].sum():.0f}%", flush=True)
        del model, place
        torch.cuda.empty_cache()
    (OUT / "dilution.json").write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
