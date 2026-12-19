"""Intervene on the addressed cell in the trained physical predictor. All other cells stay live."""

from pathlib import Path
import numpy as np, sys, time

ROOT = Path(__file__).resolve().parent
RUN = ROOT / "run"
P = ROOT.parent
sys.path.insert(0, str(P / "20261219_phase4_sword"))
from history import R, T, E, MM, DEV, torch, data, gpu_check
from cohorts import select

S = E.S
ARMS = [
    "intact",
    "space",
    "time",
    "joint",
    "generic",
    "rotate_q",
    "latest",
    "mean",
    "empty",
    "no_age",
    "repeat",
]


class Trial:
    def __init__(self, head, arm, focus):
        self.h = head
        self.arm = arm
        self.focus = focus
        self.mode = "refine"
        self.trace = []

    def inputs(self, f):
        h = self.h
        h.inputs(f)
        col = len(R.SLOT) * torch.arange(f.b, device=DEV) + self.focus
        n = f.count[col]
        assert (n > 0).all()
        self.end = f.count.cumsum(0)[col]
        self.n = n
        self.first = self.end - n
        mask = f.col % len(R.SLOT) == self.focus
        self.idx = torch.where(mask)[0]
        self.owner = f.col[self.idx] // len(R.SLOT)
        arms = self.arm
        owner = self.owner
        ix = self.idx
        self.shift = self.first[owner] + (ix - self.first[owner] + n[owner] // 2) % n[owner]
        assert torch.equal(f.col[ix], f.col[self.shift])
        space = arms[owner] == 1
        temporal = (arms[owner] == 2) | (arms[owner] == 3)
        # Change only the value on two arms. Shift the content features with it on 'joint'.
        f.event = f.evt.clone()
        f.event[ix[temporal]] = f.evt[self.shift[temporal]]
        f.origin = f.slot.clone()
        f.origin[ix[temporal]] = f.slot[self.shift[temporal]]
        f.origin[ix[space]] = f.x.slots[
            (torch.searchsorted(f.x.slots, f.slot[ix[space]]) + len(R.SLOT) // 2) % len(R.SLOT)
        ]
        r = ix[arms[owner] == 3]
        if len(r):
            u = f.event[r]
            v = f.origin[r]
            local = torch.cat([f.x.p[u, v].float(), f.x.cond[u], f.x.look[u, v, None], h.where(v)], 1)
            clock = torch.stack([f.age[r].log(), (f.scale[r] - 0.8) * 5], 1)
            f.keys[r] = (h.key(local) + h.clock(clock)).float()
        r = ix[arms[owner] == 9]
        if len(r):
            # Preserve match quality, flatten ages within the cell. Stick order remains.
            a = f.age[r].log()
            y = (f.scale[r] - 0.8) * 5
            fixed = f.age[self.end[owner[arms[owner] == 9]] - 1].log()
            f.keys[r] += h.clock(torch.stack([fixed, y], 1)).float() - h.clock(torch.stack([a, y], 1)).float()

    def retrieve(self, f, xh, i):
        h = self.h
        arm = self.arm
        k = self.focus
        z = xh.clone()
        at = f.x.slots[k]
        z[arm == 4, 0, at] = xh[arm == 4, 0][:, f.x.slots].float().mean(1).to(z.dtype)
        z[arm == 5, 0, at] = xh[arm == 5, 0, f.x.slots[(k + len(R.SLOT) // 2) % len(R.SLOT)]]
        out = h.retrieve(f, z, i)
        block = out.reshape(f.b, -1, 16)
        w = f.heads[-1][0][self.idx]
        vv = f.x.val[f.evt[self.idx], f.slot[self.idx], i].float()
        mean = torch.segment_reduce(vv, "mean", lengths=self.n)
        latest = f.x.val[f.evt[self.end - 1], f.slot[self.end - 1], i].float()
        for u, val in [(6, latest), (7, mean)]:
            # Feed the same vector to all four heads, retaining the trained head-specific output maps.
            new = torch.einsum("nj,hkj->nk", val, h.output[i])
            block[arm == u, k] = new[arm == u].to(block.dtype)
        block[arm == 8, k] = 0.0
        ii = self.idx[self.owner == 0]
        weight = w[self.owner == 0]
        self.trace.append(
            torch.stack(
                [
                    weight.sum(0),
                    weight[-1],
                    weight.amax(0),
                    weight.square().sum(0),
                    (weight * (f.age[ii].float().log()[:, None])).sum(0),
                ]
            )
        )
        return block.reshape_as(out)


def trial(m, x, h, read, t, c, seed):
    base = R.memory(x, [t])
    k = int(np.searchsorted(R.SLOT, c))
    assert int(R.SLOT[k]) == c
    ctx = R.context(m, x, base.t, True, seed)
    ids = base.col == k
    ts = base.evt[ids].cpu().numpy()
    slot = base.slot[ids].cpu().numpy()
    truth = int(x.z["packed"][t, c])
    assert 0 <= truth < 32
    prev = x.z["packed"][ts, slot]
    noise = R.random_noise(2, seed + 1)
    width = max(1, min(len(ARMS), 115000 // max(len(base.evt), 1)))
    scores = []
    trace = None
    for a in torch.arange(len(ARMS), device=DEV).split(width):
        n = len(a)
        # Pad to constant width within a site to avoid arithmetic asymmetry between first and duplicate.
        z = torch.cat([a, a[-1:].expand(width - n)])
        arm = z.repeat(2)
        f = S.expand(base, len(arm))
        ct = S.multiply(ctx, len(arm))
        ns = tuple(v.repeat_interleave(width, 0) for v in noise)
        switch = Trial(h, arm, k)
        with T.autocast(DEV, m.cfg):
            switch.inputs(f)
            p, v = R.predict(m, ct, f, switch, ns, steps=4)
        loss = (p[:, c] - x.p[t, c].float()).square().mean(-1)
        logits = S.probe(p, v, read)[:, c]
        hit = logits.argmax(-1) == truth
        ll = logits.float().log_softmax(-1)[:, truth]
        scores.append(torch.stack((loss, hit.float(), ll), 1).view(2, width, 3)[:, :n])
        if trace is None:
            trace = torch.stack(switch.trace).reshape(4, 4, 5, -1).cpu().numpy()
    res = torch.cat(scores, 1).cpu().numpy()
    assert np.isfinite(res).all()
    assert abs(res[:, 0] - res[:, -1]).max() < 0.0001, abs(res[:, 0] - res[:, -1]).max()
    return (
        res,
        trace,
        [
            t,
            c,
            len(ts),
            int(ts[-1]),
            truth,
            int(prev[-1]),
            int((prev == truth).sum()),
            int((prev >= 32).sum()),
            int(t - ts[-1]),
        ],
    )


@torch.no_grad()
def main():
    gpu_check()
    torch.cuda.set_per_process_memory_fraction(0.56)
    m, h, *_ = E.models(E.OUT / "final_1800.pt")
    read = S.load_reader(S.READER, S.CK, DEV)
    t0 = time.monotonic()
    parts = []
    for w in range(408, 504):
        dest = RUN / f"spatial{w}.npz"
        if w % 6 == 0:
            gpu_check()
        if not dest.exists():
            x = data(w, m)
            x.bp = E.beliefs(m, x, MM.Experience(x, x.z))[0]
            cohorts = select(x.z, x.d, x.truth, 852401 + w)
            results = []
            for key in ("change", "stable", "occluded"):
                for i, (t, c) in enumerate(cohorts[key][: 3 if key == "change" else 1]):
                    sc, trace, meta = trial(m, x, h, read, int(t), int(c), 1203217 + w * 40 + len(results) * 3)
                    results.append(dict(key=key, w=w, meta=meta, sc=sc, trace=trace))
            assert results
            if "--smoke" in sys.argv:
                print(results[0]["meta"], results[0]["sc"][:, :, 0], flush=True)
                return
            np.savez_compressed(dest, **{k: np.stack([r[k] for r in results]) for k in results[0]})
        parts.append(dict(np.load(dest)))
        if w % 6 == 0:
            print(
                w, round(time.monotonic() - t0, 2), int(torch.cuda.max_memory_allocated() / 2**20), flush=True
            )
    np.savez_compressed(
        ROOT / "spatial.npz", arms=ARMS, **{k: np.concatenate([r[k] for r in parts]) for k in parts[0]}
    )


if __name__ == "__main__":
    main()
