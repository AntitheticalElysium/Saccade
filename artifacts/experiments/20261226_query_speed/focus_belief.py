"""Upper three Mamba mixers and reward head on fixed histories. See FOCUS_PLAN."""

from records import D, B, load as native, np
from cpu_mamba import torch, note, load, metric
from cross import prep, stacked
from collections import defaultdict


def one(m, cfg, i):
    ev = prep(m, cfg, i)
    x = ev["mid"]
    p = x[0, ::2]
    a = m.belief.recollection
    q = a.question
    v = ev["theta"]["values"][0, 8:]
    k = ev["theta"]["key"][0, 8:]
    z = defaultdict(list)
    mstats = []
    for t in range(0, len(p), 64):
        pp = p[t : t + 64]
        y, amt, r, null = (v.squeeze(1) for v in q(pp[:, None], a.fields[0].there()[-q.P :]))
        if t == 0:
            first = a.read(torch.cat([q.norm(pp), pp.new_zeros(len(pp), q.H * (v.shape[-1] + 2))], 1))
            mstats.append(pp.new_zeros(len(pp), q.H, 6))
            continue
        age = (torch.arange(t, t + len(pp))[:, None] - torch.arange(t)).float().log()
        logits = (y * amt[..., q.part]) @ k[:t].T - r[..., None] * (age - age[:, -1:])[:, None]
        logits = torch.cat([null[..., None], logits], -1)
        prob = logits.softmax(-1)
        w = prob[:, :, 1:]
        mass = w.sum(-1, keepdim=True)
        peak = prob.amax(-1)
        hot = (logits * 50).softmax(-1)
        base = w / mass.clamp_min(1e-12)
        eff = -(base * base.clamp_min(1e-20).log()).sum(-1)
        order = logits.argmax(-1)
        pop = w.topk(min(64, t), -1).values.cumsum(-1)
        mstats.append(torch.stack([eff, peak, hot.amax(-1), order, prob[:, :, 0], pop[:, :, -1]], -1))

        def record(label, vw):
            told = torch.cat([vw @ v[:t], vw.sum(-1, keepdim=True), (vw * age[:, None]).sum(-1, keepdim=True) / 8], -1)
            z[label].append(a.read(torch.cat([q.norm(pp), told.flatten(-2)], -1)))

        record("full", w)
        record("none", w * 0)
        record("heat50", hot[:, :, 1:])
        record("exact1", torch.zeros_like(prob).scatter_(-1, order[..., None], 1.0)[:, :, 1:])
        for n in [1, 8, 64]:
            val, idx = logits[:, :, 1:].topk(min(t, n))
            record("top" + str(n), torch.zeros_like(w).scatter_(-1, idx, val.softmax(-1) * mass))
        shared = w.mean(1, keepdim=True)
        record("pooled", shared / shared.sum(-1, keepdim=True).clamp_min(1e-12) * mass)
        for j in range(4):
            on = (torch.arange(4) == j).float()[None, :, None]
            record("drop" + str(j + 1), w * (1 - on))
            record("keep" + str(j + 1), w * on)
    data = []
    for j, (tag, rows) in enumerate(z.items()):
        delta = torch.cat([first, *rows])
        xm = torch.stack([p + delta, x[0, 1::2]], 1).flatten(0, 1)
        y = m.belief.final_norm(stacked(m.belief, ev, xm[None], 3, 6))
        pred = torch.cat([torch.zeros_like(y[:, :1]), y[:, 1::2][:, :-1]], 1) * (~ev["c"]["first"])[..., None]
        data.append(metric(m, ev, pred))
    diff = abs(ev["base"] - data[0]).mean()
    assert diff < 1.0e-4, diff
    idx = np.where(~ev["c"]["first"][0].numpy())[0] - 1
    assert np.array_equal(idx, np.load(B / "craftax_metadata.npz")["clock"][i])
    note(i, "forward check", diff)
    return dict(data=np.stack(data, 1), idx=idx, stats=torch.cat(mstats).numpy()[idx], names=list(z))


@torch.no_grad()
def run():
    model, cfg = load()
    x = native("craftax", 2, "how-mamba")["rows"]
    for i in np.unique(x[:, 0].astype(int)):
        path = D / "run" / f"bel_{i}.npz"
        if path.exists():
            continue
        rows = one(model, cfg, i)
        y = x[x[:, 0] == i, 3]
        assert np.corrcoef(y, rows["data"][:, 0, 0])[0, 1] > 0.97
        np.savez_compressed(path, **rows)
    assert not torch.cuda.is_initialized()


if __name__ == "__main__":
    run()
