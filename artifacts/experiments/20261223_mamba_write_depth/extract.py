"""AP1.5's states around each result, at several depths, over whole persistent worlds (one row per action, as 20261223_world_identity/extract.py):
the percept token of the frame after action t ("post") and the command token of action t ("cmd"), after each Mamba layer.
    python extract.py        # from the repository root, GPU -> OUT/xG.npz
    python extract.py quiet  # the same states with the read switched off -> OUT/qG.npz: is a deeper state better, or an echo of what was read?"""
import os, sys, time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, os.getcwd())
from saccade import data as D, model as M, train as T
from saccade.eval import memory as E

OUT = Path.home() / ".cache/saccade_runs/20261223_mamba_write_depth"
BATCHES = [*range(24), *range(86, 89), *range(89, 95)]                   # 576 worlds to fit, 72 monitor, 144 DEV: Codex's
dev = E.DEV


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    quiet = "quiet" in sys.argv
    ck = torch.load("artifacts/saccade_ap15/p1_world1/ckpt_10.pt", map_location="cpu", mmap=True, weights_only=False)
    cfg, model = ck["cfg"], M.M0(ck["cfg"]).to(dev)
    model.load_state_dict(ck["model"])
    model.eval()
    b, o, taps = model.belief, model.outcome, {}
    if quiet:
        for p in b.association.read[-1].parameters():
            p.data.zero_()
    for i, mixer in enumerate(b.mixers):                                 # the residual stream after layer i + 1 is the next norm's input
        after = b.norms[i + 1] if i + 1 < len(b.mixers) else b.final_norm
        after.register_forward_pre_hook(lambda m, x, i=i: taps.__setitem__(i + 1, x[0]))
    b.association.register_forward_pre_hook(lambda m, x: taps.__setitem__("read at", x[0]))
    bins, tic = o.bin_of(torch.arange(-9, 12, device=dev) / 10), time.time()
    with torch.no_grad(), T.autocast(dev, cfg):
        for g in BATCHES:
            path = OUT / f"{'q' if quiet else 'x'}{g}.npz"
            if path.exists():
                continue
            eps = [D.Episode(E.STORE, g, j, len(r["actions_taken"]), r["episode_id"], str(r["world"]), r["life"]) for j, r in enumerate(D.shard(E.STORE, g))]
            rows = []
            for ids in D.worlds(eps):
                es = [eps[i] for i in ids]
                w = E.encode(model, cfg, es)
                c = w["c"]
                keep = ~c["first"]
                before = keep.roll(-1, 1)
                bp = E.believe(model, w)
                r, life = c["reward"][keep], c["episode"][keep].long()
                lp = o.bin_logp(o.features(bp, None))[keep][:, bins].float()
                half = lambda x: x.to(torch.float16).cpu().numpy()
                row = dict(reward=r.cpu().numpy(), life=(life - life[0]).cpu().numpy(), lp=lp.cpu().numpy(), bp=half(bp[keep]))
                row["post3"], row["cmd3"] = half(taps["read at"][:, ::2][keep]), half(taps["read at"][:, 1::2][before])      # before the read is added
                for k in (4, 5, 6):
                    row[f"post{k}"] = half(taps[k][:, ::2][keep])
                row["cmd6"] = half(taps[6][:, 1::2][before])
                rows.append({f"quiet {k}": row[k] for k in ("post3", "post4", "post6", "cmd6", "lp", "bp")} if quiet else row)
            np.savez(path, **{k: np.stack([q[k] for q in rows]) for k in rows[0]})
            print(g, len(rows), round(time.time() - tic), flush=True)
            D.shard.cache_clear()


if __name__ == "__main__":
    main()
