"""Claim 3, for Mamba: does it use the organs that joined on the way? The same lives (judge.life), but some fields of its past are left blank, in the key and in what it reads. And
what its questions hold: a share given to an empty part counts for nothing.

    NEW=1 ./run.sh craftax|maze blank.py CHECKPOINT OUT.npz [WORLDS]
"""
import copy, sys, time

import numpy as np
import torch
import torch.nn.functional as F

import judge as J
from saccade import data as D, model as M, train as TR

SETS = {"without what came": ("came",), "without what surprised": ("surprised",), "without either": ("came", "surprised"), "without the broken one": ("broken",), "without its belief": ("belief",),
        "without all of these": ("came", "surprised", "belief")}


def asked(tally, there):
    """What the questions of one life were like, head by head: [heads, parts] how long each part's contents were (0: empty, 1: full) and its share; [heads, 4]: how much of the
    answer came from memories and not from "nothing", their mean log age under the answer's weights, log sharpness, log recency. (Blocks with a past to ask only.)"""
    out, n = [], 0
    for y, count, fresh, none, w in tally:                               # y [1, T, heads, D], count [1, T, heads, P], w [1, T, heads, rows]
        if w.shape[-1] < 64:
            continue
        P, sharp = count.shape[-1], count.sum(-1, keepdim=True)
        long = y.unflatten(-1, (P, -1)).norm(dim=-1) * there
        got = w.sum(-1)
        far = torch.arange(w.shape[-1], 0, -1, device=w.device).float().log()               # (rows before the block: about how old each is)
        out.append(torch.cat([long, count / sharp, torch.stack([got, (w @ far) / got.clamp(min=1e-6), sharp[..., 0].log(), fresh.log()], -1)], -1).double().sum((0, 1)))
        n += y.shape[1]
    return sum(out) / max(n, 1)


@torch.no_grad()
def main(path, out, few=None):
    ck = torch.load(path, weights_only=False, map_location="cpu", mmap=True)
    cfg, tic, rows, held = ck["cfg"], time.time(), [], []
    model = M.M0(cfg).to(J.DEV).eval().requires_grad_(False)
    model.load_state_dict(ck["model"])
    f, mind = model.denoiser.place.fields, model.belief.recollection
    worlds, fields, there = J.Panel(D.load_split(cfg)).worlds, list(f.moments), f.there()[-mind.question.P:]
    with TR.autocast(J.DEV, cfg):
        for i in np.linspace(0, len(worlds) - 1, min(len(worlds), int(few or len(worlds)))).astype(int):
            seed = [0, worlds[i][0].shard, worlds[i][0].slot]
            mind.tally = []
            w, st = J.life(model, cfg, worlds[i], seed, notes=False)
            held.append(asked(mind.tally, there).cpu().numpy())
            mind.tally = None
            if not rows:                                                 # the control: its own past handed over whole must change nothing
                same = J.life(model, cfg, worlds[i], seed, notes=False, other=st)[0]["before"].float()
                print(f"handed its own past, nothing blanked: its beliefs move by {float((same - w['before'].float()).norm() / w['before'].float().norm()):.1e} of their length", flush=True)
            every = [w]
            for names in SETS.values():
                blind = copy.copy(st)
                blind.there = st.there.clone()
                blind.there[..., [fields.index(n) for n in names]] = False
                every.append(J.life(model, cfg, worlds[i], seed, notes=False, other=blind)[0])
            c = w["c"]
            r, end, on, got = c["reward"][0], c["terminated"][0], ~c["first"][0], []
            for v in every:
                h = model.outcome.features(v["before"][0], None)
                got += [model.outcome.reward_logp(h, r), F.logsigmoid(torch.where(end, 1., -1.) * -model.outcome.cont_logit(h, r).float())]
            L = len(r)
            rows.append(torch.stack([torch.full((L,), i, device=J.DEV), torch.arange(L, device=J.DEV), r, end, *got], 1)[on].float().cpu().numpy())
            print(f"worlds {len(rows)}, {time.time() - tic:.0f} s", flush=True)
    np.savez_compressed(out, rows=np.concatenate(rows), names=["own", *SETS], held=np.stack(held), fields=fields)
    J.rules(out)
    table(np.mean(held, 0), fields, f.views)


def table(z, fields, views):
    """What Mamba's questions hold, head by head: for each field, its share x how full its contents are (the two views added)."""
    P = (z.shape[1] - 4) // 2
    print("what Mamba's questions hold: for each field, its share of the question, in %, and in brackets what is left of it once empty contents are taken off")
    for h, q in enumerate(z):
        full, share, (got, far, sharp, fresh) = q[:P], q[P:2 * P], q[2 * P:]
        two = lambda x, i: 100 * x[i * views:(i + 1) * views].sum()
        print(f"  question {h + 1}: " + ", ".join(f"{n} {two(share, i):.0f} ({two(share * full, i):.0f})" for i, n in enumerate(fields)) +
              f"; sharpness {np.exp(sharp):.1f}, recency {np.exp(fresh):.2f}; {100 * got:.0f}% from memories, about {np.exp(far):.0f} steps old")


if __name__ == "__main__":
    main(*[a for a in sys.argv[1:] if a not in ("craftax", "maze")])
