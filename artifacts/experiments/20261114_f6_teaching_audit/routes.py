"""Frozen separation of current and cached belief routes on exact recent-frame pairs."""
import importlib
import json
from pathlib import Path

import numpy as np
import torch

from saccade import data as D, model as M, train as TR

HERE = Path(__file__).resolve().parent
T = importlib.import_module("artifacts.experiments.20261111_p1f5.trajectory")
DEV = T.DEV
CK = HERE.parent / "20261113_p1f6/run/ckpt_10.pt"
ROUTES = ((0, 0), (1, 1), (0, 1), (1, 0))
K = 32


@torch.no_grad()
def measure(model, cfg, row, cell, reader):
    i, episode, prefix, frames, rewards, terms, q, truth = row
    old_f, old_a, old_r, old_d = prefix
    n = len(old_f)
    f = np.concatenate([np.repeat(old_f[None], 2, 0), frames[:, :q + 1]], 1)
    action = torch.as_tensor(np.broadcast_to(np.r_[old_a, np.zeros(q + 1, dtype=np.int64)], f.shape[:2]).copy(), device=DEV)
    prev = torch.cat([action.new_full((2, 1), -1), action[:, :-1]], 1)
    rw = torch.as_tensor(np.column_stack([np.repeat(np.r_[0., old_r][None], 2, 0), rewards[:, :q]]), device=DEV, dtype=torch.float32)
    td = torch.as_tensor(np.column_stack([np.repeat(np.r_[False, old_d][None], 2, 0), terms[:, :q]]), device=DEV)
    fix = D.fixation_prior(np.random.default_rng(12000 + i), (f.shape[1],))
    fix = torch.as_tensor(np.broadcast_to(fix, (*f.shape[:2], 2)).copy(), device=DEV)
    query = torch.as_tensor(D.fixation_prior(np.random.default_rng(15000 + i), ()), device=DEV)
    assert np.array_equal(f[0, -8:], f[1, -8:]) and torch.equal(prev[0, -8:], prev[1, -8:])
    assert torch.equal(rw[0, -8:], rw[1, -8:]) and torch.equal(td[0, -8:], td[1, -8:])
    with TR.autocast(DEV, cfg):
        p = model.perception(torch.as_tensor(f, device=DEV), fix)
        y, _ = model.belief(model.belief.tokens(model.belief.percept_embed(p), rw, td, action), model.belief.initial(2, DEV))
        bp = torch.cat([torch.zeros_like(y[:, :1]), y[:, 1::2][:, :-1]], 1)
        assert all(torch.equal(z[0, -8:], z[1, -8:]) for z in p.parts())
        real = model.perception(torch.as_tensor(frames[:, q:q + 2], device=DEV), query[None, None].expand(2, 2, -1))
        assert np.array_equal(reader(torch.cat([real.p[:, :, cell], real.v], -1).float())["y"].argmax(-1).cpu().numpy(), truth)
        direction = (real.p[0, 1, cell] - real.p[1, 1, cell]).float()
        assert direction.square().sum() > .01
        caches = []
        for past_branch in range(2):
            cache = model.denoiser.new_cache()
            rng = torch.Generator(device=DEV).manual_seed(14000 + i)
            for t in range(n + q - 7, n + q + 1):
                cache = M.context_pass(model.denoiser, tuple(z[:1, t:t + 1] for z in p.parts()),
                                       prev[:1, t:t + 1], model.belief.memory(bp[past_branch:past_branch + 1, t:t + 1]),
                                       fix[:1, t:t + 1], cache, cfg, rng)
            caches.append({"t": cache["t"], "kv": [tuple(z.expand(K, *z.shape[1:]) for z in kv) for kv in cache["kv"]]})
        out = {}
        for past, current in ROUTES:
            z = M.sample(model.denoiser, [tuple(x.shape[2:]) for x in p.parts()], action.new_zeros(K, 1),
                         model.belief.memory(y[current:current + 1, -1:]).expand(K, -1, -1, -1),
                         query[None, None].expand(K, 1, -1), caches[past], cfg,
                         torch.Generator(device=DEV).manual_seed(16000 + i))
            digit = reader(torch.cat([z[0][:, 0, cell], z[2][:, 0]], 1).float())["y"].argmax(-1)
            step = ((z[0][:, 0, cell].float() - real.p[1, 1, cell].float()) * direction).sum(-1) / direction.square().sum()
            event = (digit > truth[0, 0]) if cell == 63 else (digit < truth[0, 0])
            out[f"{past}{current}"] = {"rate": float(event.float().mean()), "exact_due_digit": float((digit == truth[0, 1]).float().mean()),
                                      "projection": float(step.mean())}
    return {"episode": episode, "routes": out}


def main():
    torch.set_num_threads(2)
    model, cfg = T.NP.IF.load(CK)
    readers = T.readers(model, cfg, (63, 64))
    report = {"checkpoint_sha256": TR.file_sha256(CK)}
    for name, cell in (("recovery", 63), ("hunger", 64)):
        rows = [measure(model, cfg, r, cell, readers[cell][0]) for r in T.pair_rows(name)]
        report[name] = {"pairs": rows, "means": {k: {m: float(np.mean([r["routes"][k][m] for r in rows]))
                                                  for m in ("rate", "exact_due_digit", "projection")} for k in rows[0]["routes"]}}
        print(name, report[name]["means"], flush=True)
    (HERE / "ROUTES.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
