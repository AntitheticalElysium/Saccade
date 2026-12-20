"""Stage B/C readings (PLAN.md): a trained arm's G1 flow error per periphery cell (and per frame for lighting and the
glimpse) on every frame of the test worlds, through AP1's own chunked pass (p1_losses, no gradient). Noise levels and
noise are seeded per stream group, chunk, microbatch and draw, so every arm sees the same corruption.

    PYTHONPATH=. MAMBA_DETERMINISTIC=1 python evaluate.py control|oracle [checkpoint]
"""

import sys
from importlib import import_module
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
TL = import_module("artifacts.experiments.20261220_law_demand.train")    # patches as in training
TR, R, M, T, torch, CFG, DEV = TL.TR, TL.R, TL.M, TL.T, TL.torch, TL.CFG, TL.DEV

STASH = []


def cellwise(den, x0, prev_action, memory, fix, episode, valid, sc, bootstrap, start, levels=None, noise=None,
             place=None, pos=None):
    """saccade.model.shortcut_loss's flow term (no bootstrap rows), keeping the per-cell / per-part errors."""
    assert not bootstrap.any()
    k = sc["k_max"]
    B, L = x0[0].shape[:2]
    levels = [M.shortcut_levels((B, L), k, bootstrap, x0[0].device) for _ in range(2)]
    noise = tuple(torch.randn_like(t) for t in x0)
    tau = [s.float() / k for s in M._parts(tuple(lv[0] for lv in levels))]
    code = lambda s_, e_: tuple(M.shortcut_code(a, b, k) for a, b in zip(s_, e_))
    zt = tuple((1 - M._bcast(t, x)) * n + M._bcast(t, x) * x for x, n, t in zip(x0, noise, tau))
    w = [sc["ramp"][0] * t + sc["ramp"][1] for t in tau]
    if place is not None:
        place.scale = w[0]
    out = den(zt, code(*zip(*levels)), prev_action, memory, fix, episode, valid, *([] if place is None else [place]), pos=pos)
    err = [M._bcast(wt, x) * (o.float() - x) ** 2 for o, x, wt in zip(out, x0, w)]
    STASH.append((err[0].mean(-1), err[1].mean((-1, -2)), err[2].mean(-1)))      # [B, L, 81], [B, L], [B, L]
    return sum(e.flatten(2).sum(-1) for e in err) / sum(t[0, 0].numel() for t in x0)


def main(arm, path=None, smoke=False, switch="on"):
    m, opt, head, cfg = TL.load(arm)
    del opt
    torch.cuda.empty_cache()
    ck = torch.load(path or HERE / "run" / f"{arm}_{CFG['training']['updates']}.pt", map_location=DEV, weights_only=False)
    missing, unexpected = m.load_state_dict(ck["model"], strict=False)
    assert not unexpected and not [k for k in missing if k.startswith(tuple(f"{p}." for p in CFG["training"]["trainable"]))]
    if ck["oracle"] is not None:
        m.belief.oracle.load_state_dict(ck["oracle"])
    if m.belief.read is not None:
        assert ck.get("read") is not None
        m.belief.read.load_state_dict(ck["read"])
    m.harmoniser.load_state_dict(ck["harmoniser"])
    m.eval().requires_grad_(False)
    M.shortcut_loss = cellwise
    worlds = [b * 24 + j for b in CFG["data"]["test_batches"] for j in range(24)][: 8 if smoke else None]
    if switch != "on":                                                   # source switches: the varied worlds only
        worlds = [w for w in worlds if TL.law_vector(w).any()]
    Bs, micro, draws = CFG["data"]["streams"], CFG["data"]["microbatches"], CFG["evaluation"]["draws"]
    out = {}
    dummy = {"none": torch.zeros(1)}
    for gi in range(0, len(worlds), Bs):
        group = worlds[gi:gi + Bs]
        streams = [TR.Stream(w, R.data(w), m) for w in group]
        laws = torch.tensor(np.stack([TL.law_vector(w) for w in group]), device=DEV)
        acc = {w: dict(p=np.zeros((st.n, 81), np.float32), v=np.zeros(st.n, np.float32), g=np.zeros(st.n, np.float32),
                       seen=np.zeros(st.n, np.int16)) for w, st in zip(group, streams)}
        carry = m.belief.initial(len(group), DEV)
        cache = torch.zeros(len(group), TR.P + 1, cfg["belief"]["width"], device=DEV)
        record = m.record.zero(len(group), DEV)
        chunk_i = 0
        while not all(st.done() for st in streams) and not (smoke and chunk_i == 3):
            live = [st if not st.done() else None for st in streams]
            hold = next(st for st in streams if not st.done())           # a finished world's slot replays a live one, masked
            c, Pf, ts = TR.chunk([st or hold for st in live])
            for b, st in enumerate(live):
                if st is None:
                    ts[b] = -1
                    c["valid"][b] = False
            boot = np.zeros(len(group), bool)
            for mi, rows in enumerate(np.array_split(np.arange(len(group)), micro)):
                r = list(rows)
                m.perception.stored = M.Percept(Pf.p[r], Pf.g[r], Pf.v[r], Pf.fix[r])
                m.belief.law = laws[r] if m.belief.oracle is not None else None
                if m.belief.read is not None:
                    qt = torch.as_tensor(ts[r, TR.P:], device=DEV)
                    m.belief.store = TL.store(m.belief, [streams[b].exp for b in r], qt,
                                              torch.as_tensor(c["valid"][r, TR.P:], device=DEV), [streams[b].bp for b in r])
                    if switch == "deny":
                        m.belief.store.mask[:] = False
                    elif switch == "no_earlier":
                        m.belief.store.mask &= m.belief.store.earlier == 0
                m.denoiser.place.current = TR.MM.WorldReads(head, m.denoiser, [(streams[b].xw, ts[b]) for b in r],
                                                            Pf.fix[r], state=dummy)
                for d in range(draws):
                    torch.manual_seed(int(1e6 * (gi + 1) + 1000 * chunk_i + 10 * mi + d))
                    STASH.clear()
                    with torch.no_grad():
                        o = T.p1_losses(m, {kk: v[r] for kk, v in c.items()}, M.carry_rows(carry, r), cache[r], None, cfg,
                                        boot[r], CFG["training"]["first_update"], None, record[r], None, dummy)
                    assert len(STASH) == 1
                    ep, eg, ev_ = (x[:, TR.P:].float().cpu().numpy() for x in STASH[0])
                    if d == 0:
                        _, c_new, cache_new, rec_new = o[:4]
                        seen = m.belief.seen                             # beliefs at encoding, as in training
                        for i, b in enumerate(r):
                            okb = ts[b] >= 0
                            streams[b].bp[torch.as_tensor(ts[b][okb], device=DEV)] = \
                                seen[i, torch.as_tensor(np.flatnonzero(okb), device=DEV)].float()
                    for i, b in enumerate(r):
                        if live[b] is None:
                            continue
                        tt = ts[b, TR.P:]
                        ok = (tt >= 0) & c["valid"][b, TR.P:]
                        a = acc[group[b]]
                        a["p"][tt[ok]] += ep[i, ok] / draws
                        a["g"][tt[ok]] += eg[i, ok] / draws
                        a["v"][tt[ok]] += ev_[i, ok] / draws
                        if d == 0:
                            a["seen"][tt[ok]] += 1
                M.carry_put(carry, r, c_new)
                cache[r] = cache_new
                record[r] = rec_new
            for st in streams:
                if not st.done():
                    st.t += TR.S
            chunk_i += 1
        for w in group:
            out[w] = acc[w]
        print(arm, gi + len(group), flush=True)
    np.savez_compressed(HERE / "run" / f"{'smoke_' if smoke else ''}eval_{arm}{'' if switch == 'on' else '_' + switch}.npz", worlds=np.array(worlds),
                        **{f"{k}_{w}": (v.astype(np.float16) if k == "p" else v) for w, a in out.items() for k, v in a.items()})


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    sw = next((a[9:] for a in sys.argv if a.startswith("--switch=")), "on")
    main(args[0], args[1] if len(args) > 1 else None, "--smoke" in sys.argv, sw)
