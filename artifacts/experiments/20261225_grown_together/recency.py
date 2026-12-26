"""How strongly does today's Craftax world prefer the newest sighting? The learned clock of its reader, met with its own questions over three whole DEV worlds: the change of a
sighting's score when its age is multiplied by e. Nothing is trained.

    ./run.sh craftax recency.py          (heads 1 and 2 blend; 3 and 4 take the newest match first by construction)
"""
import numpy as np
import torch

from saccade import data as D, model as M, train as TR
from saccade.eval import memory as E

DEV, KEPT = E.DEV, 400                                                   # questions kept per read
ck = torch.load(TR.ROOT / "artifacts/saccade_ap15/p1_world1/ckpt_10.pt", weights_only=False, map_location="cpu", mmap=True)
cfg = ck["cfg"]
model = M.M0(cfg).to(DEV).eval()
model.load_state_dict(ck["model"])
place, den, asked, dice = model.denoiser.place, model.denoiser, [], torch.Generator(DEV).manual_seed(0)
place.query.register_forward_hook(lambda m, x, q: asked.append(q[torch.randperm(len(q), device=DEV, generator=dice)[:KEPT]].float().cpu()))
dev = [e for e in D.load_split(cfg)["dev"] if e.store == E.STORE]
P, tc, k = cfg["data"]["context_prefix"], cfg["shortcut"]["context_signal"], den.k_max
with torch.no_grad(), TR.autocast(DEV, cfg):
    for world in D.worlds(dev)[:3]:                                      # the store is written over the world as in life (saccade/eval/memory.py, world_reads)
        w = E.encode(model, cfg, [dev[i] for i in world])
        c, seen, before, L = w["c"], w["P"], E.believe(model, w), w["c"]["first"].shape[1]
        st, noise = place.store(1, P + L, DEV, blank=P), torch.Generator(DEV).manual_seed(1)
        for a in range(0, L, 64):
            j = torch.arange(a - P, min(a + 64, L), device=DEV)
            ok, j = j[None] >= 0, j.clamp(min=0)
            cc = {**{n: c[n][:, j] for n in ("position", "episode", "world", "first", "prev_action", "fixation")}, "valid": ok}
            run = place.run(st, M.Percept(*(z[:, j[P:]] for z in (*seen.parts(), seen.fix))), cc, P)
            z = tuple(q[:, j] for q in seen.parts())
            z = tuple(q.to(o.dtype) for q, o in zip(M.context_noise(tuple(q.float() for q in z), tc / k, noise), z))
            code = torch.full(ok.shape, M.shortcut_code(tc, k.bit_length() - 1, k), device=DEV)
            den(z, code, cc["prev_action"], (model.belief.memory(before[:, j]), w["record"][:, j.cpu()].to(DEV)), cc["fixation"], cc["episode"], ok, cc["position"], run)
            st.t += len(j) - P
q, ages = torch.cat(asked).view(-1, place.H, place.hd), torch.tensor([8., 32., 128., 512., 2048.])
clock = place.clock.float().cpu()(torch.stack([ages.log(), torch.ones(5)], -1)).view(5, place.H, place.hd).detach()      # (at a perfect match of the spot)
score = torch.einsum("nhd,ahd->nha", q, clock) / place.hd ** .5
for h, x in enumerate(((score[..., 1:] - score[..., :-1]) / np.log(4)).transpose(0, 1).flatten(1).numpy()):
    print(f"head {h + 1}: {np.median(x):+.2f} [{np.percentile(x, 10):+.2f}, {np.percentile(x, 90):+.2f}] (median, 10th and 90th percentiles over {len(q)} questions and ages 8 to 2,048)")
