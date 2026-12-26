"""Paired CPU-only Craftax read interventions on saved checkpoints.
Recompute the pre-read residuals once per target. Upper layers never write into earlier layers.
History interventions use intact stored rows, including stored content conditioned on its own past.
"""

import sys
import gc
import numpy as np
import torch
from cpu_mamba import D, R, NEW, E, NAME, metric, note, load, encode, fetch_native, yhat, TRAIN
from design import groups


def stacked(b, ev, x, lo, hi):
    seq = ev["seq"]
    for j in range(lo, hi):
        m = b.mixers[j]
        s = m.initial(1, "cpu")
        # Bounded temporaries. seq_idx is numbered relative to the last frame of the preceding piece.
        chunks = []
        for u in range(0, x.shape[1], 1024):
            piece = seq[:, u : u + 1024] - (seq[:, u - 1 : u] if u else 0)
            v, s = m(b.norms[j](x[:, u : u + 1024]), s, piece)
            chunks.append(v)
        x = x + torch.cat(chunks, dim=1)
    return x


def prep(model, cfg, idx, check=False):
    ev = encode(model, cfg, idx)
    c = ev["c"]
    b = model.belief
    x = b.tokens(ev["e"], c["reward"], c["terminated"], c["action"])
    first = c["first"]
    ev["seq"] = first.long().cumsum(1).repeat_interleave(2, 1)
    ev["mid"] = stacked(b, ev, x, 0, 3)
    if NEW:
        a = b.recollection
        assert a.layer == 3
        before, _, st = TRAIN.live(model, cfg, c, ev["pe"], ev["e"], None, gen=None)
        past = a.past(st)
        assert torch.equal(past.born[0, 8:], torch.arange(8, st.t))
        memo = {"key": past.key, "values": past.what}
        ev["base"] = metric(model, ev, before)
    else:
        a = b.association
        assert a.layer == 3
        p = ev["mid"]
        memo = {
            "key": a.key(a.norm(p[:, 1::2])).softmax(-1),
            "values": a.value(p[:, ::2]).softmax(-1),
            "first": first,
        }
        if check:
            ev["base"] = metric(model, ev, yhat(model, ev))
    ev["theta"] = memo
    ev.pop("pe")
    ev.pop("e")
    return ev


def newask(b, ev, d, kind):
    a = b.recollection
    x = ev["mid"]
    p = x[:, ::2]
    first = ev["c"]["first"]
    since = torch.where(first, torch.arange(p.shape[1]), 0).cummax(1).values
    out = []
    if d is None:
        mem = a.nothing(1, "cpu", 1)
        key, v = mem.key, mem.what
    else:
        key, v = d["key"], d["values"]
    for t in range(0, p.shape[1], 64):
        j = min(t + 64, p.shape[1])
        stop = min(key.shape[1], 8 + t)
        cuts = [t]
        if kind == "life":
            cuts.extend(t + 1 + int(q) for q in torch.where(first[0, t + 1 : j])[0])
        cuts.append(j)
        for m, n in zip(cuts, cuts[1:]):
            born = torch.arange(stop)[None, :]
            minrow = 8 + (int(since[0, m]) if kind == "life" else 0)
            born = born.masked_fill(born < minrow, -1)
            out.append(
                a.ask(
                    p[:, m:n],
                    key[:, :stop],
                    v[:, :stop],
                    born,
                    torch.tensor([m + 8]),
                    torch.full((1, n - m), t == 0, dtype=torch.bool),
                )
            )
    out = torch.cat(out, 1)
    return torch.stack((p + out, x[:, 1::2]), 2).flatten(1, 2)


def oldask(b, ev, d, kind):
    a = b.association
    x = ev["mid"]
    first = ev["c"]["first"]
    T = first.shape[1]
    if d is not None:
        f = d["first"]
        fresh = f if kind == "life" else torch.arange(f.shape[1])[None] == 0
        table = a.scan(a.initial(1, "cpu"), d["key"], d["values"], f, fresh)[0]
        if table.shape[1] < T:
            table = torch.cat([table, table[:, -1:].expand(-1, T - table.shape[1], -1, -1)], 1)
        table = table[:, :T]
    else:
        table = torch.zeros((1, 1, a.key.out_features, a.value[1].out_features))
    init = a.initial(1, "cpu")
    a.scan = lambda *args: (table, init)
    try:
        return a(x, init, first)[0]
    finally:
        del a.scan


def replay(model, ev, d, kind):
    b = model.belief
    x = (newask if NEW else oldask)(b, ev, d, kind)
    y = b.final_norm(stacked(b, ev, x, 3, 6))
    pred = torch.cat([torch.zeros_like(y[:, :1]), y[:, 1::2][:, :-1]], 1) * (~ev["c"]["first"])[..., None]
    return metric(model, ev, pred)


def compare(i, ev, r, ref):
    ans = {}
    if "base" in ev:
        d = abs(ev["base"] - r["own"])
        ans["mean_rebuild"] = float(d.mean())
        ans["max_rebuild"] = float(d.max())
        assert ans["mean_rebuild"] < 0.0001, (i, ans)
    if ref:
        p = ref[i]
        np.testing.assert_allclose(ev["c"]["reward"][~ev["c"]["first"]].numpy(), p[:, 2])
        ans["delta_cpu_gpu"] = float((r["own"][:, 0] - p[:, 4]).mean())
        ans["corr"] = float(np.corrcoef(r["own"][:, 0], p[:, 4])[0, 1])
        assert ans["corr"] > 0.97, (i, ans)
        if NEW:
            for j, arm in enumerate(("other", "none")):
                ans[arm] = float(((r["own"][:, 0] - r[arm][:, 0]) - (p[:, 4] - p[:, 6 + 2 * j])).mean())
    return ans


@torch.no_grad()
def main():
    case = sys.argv[3] if len(sys.argv) > 3 else "run"
    branches, sets = groups()
    w, cfg = load()
    ref = fetch_native()
    prefix = f"{NAME}_{E}"
    ids = [0, 72] if case == "smoke" else list(range(144))
    target = set(ids)
    cache = {}
    scores = {}
    for i in ids:
        ev = prep(w, cfg, i, check=(i % 24 == 0))
        cache[i] = ev
        if i % 6 == 0 or case == "smoke":
            note("ready", i, "of", len(ids), "length", ev["mid"].shape[1] // 2)
        if i % 12 == 0:
            gc.collect()
    for i in ids:
        ep = cache[i]
        ans = {}
        file = R / f"measure_{prefix}_{i}.npz"
        if file.exists() and case == "run":
            ans = dict(np.load(file))
        else:
            for kind, who in branches.items():
                other = who[i]
                if other == -2 or (other >= 0 and other not in target):
                    continue
                donor = cache[other]["theta"] if other >= 0 else None
                ans[kind] = replay(w, ep, donor, kind)
            if case == "run":
                with file.with_suffix(".part").open("wb") as f:
                    np.savez_compressed(f, **ans)
                file.with_suffix(".part").replace(file)
        scores[i] = ans
        chk = compare(i, ep, ans, ref)
        if i % 3 == 0 or case == "smoke":
            note("scored", i, "gap", np.mean(ans["own"][:, 0] - ans["other"][:, 0]), chk)
        if i % 12 == 0:
            gc.collect()
    if case == "run":
        v = np.array(
            [[scores[k].get(n, np.full((2520, 2), np.nan, np.float32)) for n in branches] for k in ids], np.float32
        )
        assert v.shape == (144, len(branches), 2520, 2) and np.isfinite(v[:, :4]).all()
        np.savez_compressed(D / f"forecast_{prefix}.npz", values=v, names=list(branches), ids=ids)
        note("mean", v[:, :4, :, 0].mean((0, 2)))
    assert not torch.cuda.is_initialized()


if __name__ == "__main__":
    main()
