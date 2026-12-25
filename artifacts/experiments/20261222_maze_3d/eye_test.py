"""Is there anything for the eye to learn here? (The user, 22 December: test its recipe on the mazes before relying on it.)
At each of some 500 held-out moments, every one of the 49 looks is scored by the eye's own teacher (gaze_credit.scores), twice under
independent noise and for two windows the next frame is asked about. No eye is trained or read.

    PYTHONPATH=<the maze arm, or the repository for AP1.5> python -P eye_test.py CHECKPOINT OUT.json [MOMENTS]

  outcome    log-likelihood of the next reward and continuation after each look. It holds no noise. Its best look is chosen knowing what
             followed, so it is a ceiling: an untrained network shows what chance spread gives
  visual     log-likelihood of a window of the next frame. Its spread mixes signal and noise: what agrees between the two noises is signal
A look's worth is read without bias: the look the first scoring prefers, scored by the second, against the average look.
"""
import json, sys
from pathlib import Path

import numpy as np
import torch

from saccade import data as D, gaze_credit as GC, model as M, train as TR

DEV, WARM = torch.device("cuda"), 48


@torch.no_grad()
def main():
    ck = torch.load(sys.argv[1], weights_only=False, map_location="cpu", mmap=True)
    cfg, want = ck["cfg"], int(sys.argv[3]) if len(sys.argv) > 3 else 512
    model = M.M0(cfg)
    if hasattr(TR, "set_location"):
        TR.set_location(model.to(DEV), cfg)
    model.load_state_dict(ck["model"])
    model.to(DEV).eval()
    den, n, tc = model.denoiser, cfg["data"]["streams"], cfg["shortcut"]["context_signal"]
    tau, code = tc / den.k_max, M.shortcut_code(tc, den.k_max.bit_length() - 1, den.k_max)
    eps, rng, L = D.load_split(cfg)["monitor"], np.random.default_rng(0), WARM + 2
    eps = [e for e in eps if e.T > L]
    sites = []                                                           # half where a reward follows the look, half anywhere: (episode, last frame, reward)
    for i, e in enumerate(eps):
        r = D.episode_fields(e)["rewards"].numpy()
        paid = np.flatnonzero(r[L - 2:] != 0) + L - 1
        sites += [(i, int(t), 1) for t in rng.permutation(paid)[:max(1, want // len(eps))]] + [(i, int(rng.integers(L - 1, e.T + 1)), 0) for _ in range(max(1, want // len(eps) // 2))]
    sites = [sites[k] for k in rng.permutation(len(sites))]
    pick = [s for s in sites if s[2]][:want // 2] + [s for s in sites if not s[2]][:want // 2]
    pick = [pick[k] for k in rng.permutation(len(pick))][:len(pick) // n * n]
    fields, scores = [k for k in ("reward", "terminated", "action", "felt")], []
    for b in range(0, len(pick), n):
        batch = pick[b:b + n]
        look = D.fixation_prior(np.random.default_rng(b), (n, L))
        recs = [[(int(e), j + 1, t, *xy) for t, xy in zip(range(end - L + 1, end + 1), look[j])] for j, (e, end, _) in enumerate(batch)]
        d = {k: torch.as_tensor(v, device=DEV) for k, v in D.gather(eps, recs, cfg["memory"].get("sensor")).items()}
        d["first"][:, 0] = True
        gen, t, past = torch.Generator(DEV).manual_seed(b), L - 2, slice(L - 10, L - 2)
        with TR.autocast(DEV, cfg):
            p, v = model.perception.periphery(d["frames"])
            g = torch.cat([model.perception.sharp(M.crop(d["frames"][:, a:a + 16], d["fixation"][:, a:a + 16]).flatten(0, 1)).unflatten(0, (n, -1)) for a in range(0, L, 16)], 1)
            reads, rs = model.record.scan(p, d["first"], model.record.zero(n, DEV))
            x = model.belief.tokens(model.belief.percept_embed(M.Percept(p, g, v, d["fixation"]), rs), *(d[k] for k in fields if k in d))
            y, carry = model.belief(x[:, :2 * t], model.belief.initial(n, DEV))          # Mamba before the look's frame
            before = torch.cat([torch.zeros_like(y[:, :1]), y[:, 1::2]], 1).float()      # the belief predicted for each frame up to the look's
            noise = [tau * q + (1 - tau) * torch.randn(q.shape, device=DEV, generator=gen) for q in (p, g, v)]
            hist = tuple(q[:, past] for q in noise)
            cache = GC.prefix_cache(den, hist, torch.full_like(d["prev_action"][:, past], code), d["prev_action"][:, past],
                                    (model.belief.memory(before[:, past]), reads[:, past]), d["fixation"][:, past], d["position"][:, past])
            idx, every = torch.arange(n, device=DEV), torch.arange(49, device=DEV).expand(n, -1)
            blank = (1 - tau) * torch.randn(g[:, t:t + 1].shape, device=DEV, generator=gen)
            now = (noise[0][:, t:t + 1], blank, noise[2][:, t:t + 1]), (model.belief.memory(before[:, t:t + 1]), reads[:, t:t + 1])
            out = []
            for probe in torch.randint(49, (2, n), device=DEV, generator=gen):
                for seed in (b + 1, b + 100003):
                    out.append(torch.cat([GC.scores(model, cfg, M.Percept(p, g, v, d["fixation"]), d, reads, rs, idx, torch.full_like(idx, t), w, probe, seed, *now, cache, carry)
                                          for w in every.split(7, 1)], 1))
        scores.append(torch.stack(out, 1).float().cpu())                 # [n, probe and noise (4), 49, 2]
        print(b + n, len(pick), flush=True)
    s, paid = torch.cat(scores).double().numpy(), np.array([q[2] for q in pick]) == 1
    centred = s - s.mean(2, keepdims=True)
    visual, outcome = centred[..., 1], centred[:, 0, :, 0]
    agree = lambda a, b: float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))
    best = lambda by, on: np.take_along_axis(on, by.argmax(1)[:, None], 1)[:, 0]

    def mean(x):
        k = np.random.default_rng(0).integers(len(x), size=(4000, len(x)))
        return [float(x.mean()), *np.percentile(x[k].mean(1), [2.5, 97.5]).tolist()]
    res = {"moments": len(s), "visual: agreement between noises": agree(visual[:, 0], visual[:, 1]), "visual: agreement between windows asked about": agree(visual[:, 0] + visual[:, 1], visual[:, 2] + visual[:, 3]),
           "visual: spread over looks (nats per value)": float(visual.std()), "visual: the preferred look, scored again (nats per value)": mean(best(visual[:, 0], visual[:, 1])),
           "visual: the preferred look, for another window": mean(best(visual[:, 0] + visual[:, 1], (visual[:, 2] + visual[:, 3]) / 2)),
           "outcome: the best look against the average, before a reward (nats)": mean(outcome[paid].max(1)), "outcome: the same, elsewhere (nats)": mean(outcome[~paid].max(1)),
           "outcome: loss before a reward, average look (nats)": float(-s[paid, 0, :, 0].mean())}
    Path(sys.argv[2]).write_text(json.dumps(res, indent=1) + "\n")
    np.savez_compressed(Path(sys.argv[2]).with_suffix(".npz"), scores=s.astype(np.float32), paid=paid, sites=np.array(pick))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
