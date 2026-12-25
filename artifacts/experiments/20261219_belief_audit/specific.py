"""Counterfactual cue ranking. Consumer weights and historical entries are frozen."""

import sys
import time
import numpy as np
import torch
from beliefs import E, M, R, T, DEV, MM, load, temporal, ROOT
from binding import set_labels
from archive import HISTORY, Boot, save


@torch.no_grad()
def query(m, x):
    b = m.belief
    initial = b.initial(1, DEV)
    r = m.record.zero(1, DEV)
    history = []
    for i in range(0, x.n, 256):
        ts = torch.arange(i, min(x.n, i + 256), device=DEV)
        first = torch.as_tensor(x.z["first"], device=DEV)[ts][None]
        with T.autocast(DEV, m.cfg):
            p = M.Percept(
                x.p[ts][None].float(), x.g[ts][None].float(), x.v[ts][None].float(), x.fix[ts][None]
            )
            _, rs = m.record.scan(p.p, first, r)
            r = rs[:, -1].clone()
            tok = b.tokens(
                b.percept_embed(p, rs),
                *(torch.as_tensor(x.z[k], device=DEV)[ts][None] for k in ["reward", "done", "act"]),
            )
            lo, initial = temporal(
                b, tok, initial, first.long().cumsum(1).repeat_interleave(2, dim=1), range(3)
            )
            history.append(b.read.q(torch.cat([lo[:, ::2], tok[:, ::2]], -1)).float())
    return torch.cat(history, dim=1)


@torch.no_grad()
def world(m, w):
    x = R.device(R.data(w))
    cs = E.cases(w)
    e = MM.Experience(x, x.z)
    h = m.belief.read
    ts = np.array([c["t"] for c in cs])
    assert (ts - x.d["first"][ts] >= 7).all()
    do = np.flatnonzero(x.z["act"] == 5)
    prior = np.searchsorted(do, ts - 8, side="right") - 1
    supported = prior >= 0
    ind = np.stack([ts, ts - 7, np.where(supported, do[prior.clip(min=0)], ts - 7)])
    Q = query(m, x)[0, ind]
    f = MM.store_context(
        m.belief,
        [e],
        torch.tensor(ts[None], device=DEV),
        torch.ones(1, len(ts), device=DEV, dtype=torch.bool),
    )
    valid = set_labels(w, x, cs)[:, : f.mask.shape[-1]]
    mask = f.mask[0]
    assert (valid <= mask).all()
    with T.autocast(DEV, m.cfg):
        k = h.k(f.key_in).float().view(-1, 4, 32)
        scores = torch.einsum("blhd,ehd->blhe", Q.view(3, len(ts), 4, 32), k).float() / 32**0.5
        nil = h.null(Q).float()
    logits = scores[:, :, :2].masked_fill(~mask[None, :, None], -torch.inf)
    weights = logits.softmax(-1)
    frac = (weights * valid[None, :, None]).sum(-1)
    odds = logits.logsumexp(-1) - nil
    # Keep the pool and only change the question.
    acts = e.act[: mask.shape[1], 5].bool()
    ref = mask & f.earlier[0].bool() & acts[None]
    same = torch.zeros_like(ref)
    g, j = divmod(w, 24)
    z = np.load(HISTORY / "run" / f"logged{g}.npz")
    for n, c in enumerate(cs):
        idx = z["time"][j, z[c["tag"]][j] & ~z["dead"][j]]
        same[n, idx[idx < mask.shape[1]]] = True
    same = same & ref
    assert (valid <= same).all()
    return dict(
        world=np.full(len(cs), w),
        t=ts,
        doprior=supported,
        tag=np.array([c["tag"] for c in cs]),
        mass=frac.permute(1, 0, 2).cpu().numpy(),
        z=odds.permute(1, 0, 2).cpu().numpy(),
        random=(valid.sum(1) / mask.sum(1)).cpu().numpy(),
        random_do=(valid.sum(1) / ref.sum(1)).cpu().numpy(),
        random_same=(valid.sum(1) / same.sum(1)).cpu().numpy(),
        same_mass=(weights[0] * same[:, None]).sum(-1).cpu().numpy(),
    )


def summary():
    d = dict(np.load(ROOT / "specific.npz"))
    out = {}
    for tag in ["all", "drink", "cow", "plant"]:
        sel = d["tag"] == tag if tag != "all" else d["t"] >= 0
        b = Boot(d["world"][sel])
        info = dict(n=int(sel.sum()), worlds=len(b.keys))
        for k in ["random", "random_do", "random_same", "mass", "same_mass"]:
            info[k] = d[k][sel].mean(0)
        for i in range(2):
            for j in (1, 2):
                keep = (sel & d["doprior"]) if j == 2 else sel
                y = d["mass"][keep, :, i]
                info[f"head{i}_vs{j}"] = Boot(d["world"][keep]).estimate(y[:, 0] - y[:, j])
        out[tag] = info
        print(tag, info["n"], info["mass"].round(5), info["head1_vs1"])
    save("specific", out)


if __name__ == "__main__":
    if "--report" not in sys.argv:
        m, *_ = load()
        rows = []
        tic = time.monotonic()
        for i, w in enumerate(np.unique(np.load(ROOT / "counters.npz")["world"])):
            rows.append(world(m, int(w)))
            if i % 4 == 0:
                print(w, round(time.monotonic() - tic, 1), flush=True)
        np.savez_compressed(
            ROOT / "specific.npz", **{k: np.concatenate([d[k] for d in rows]) for k in rows[0]}
        )
    summary()
