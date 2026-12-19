"""Withhold Mamba's read during real history and cross with withholding the spatial result on a returned cell."""

from spatial import R, T, E, MM, torch, np, ROOT, RUN, DEV, gpu_check, S
from history import data
from grade import estimates
import time, json


class Switch:
    def __init__(self, h, cut, k):
        self.mode = "refine"
        self.h = h
        self.cut = cut
        self.k = k

    def retrieve(self, f, x, j):
        y = self.h.retrieve(f, x, j)
        z = y.reshape(f.b, -1, 16)
        z[self.cut, self.k] = 0
        return z.reshape_as(y)


def grade(m, x, h, probe, bp, t, c, seed):
    n = 2
    k = int(np.searchsorted(R.SLOT, c))
    f = R.memory(x, [t])
    focus = f.col == k
    eligible = f.evt[focus]
    assert (eligible <= t - 5).all() or (x.z["life"][eligible.cpu().numpy()] < x.z["life"][t]).any()
    contexts = []
    noise = R.random_noise(2, seed + 1)
    with T.autocast(DEV, m.cfg):
        g = S.expand(f, 4)
        h.inputs(g)
        switch = Switch(h, torch.arange(4, device=DEV) % 2 == 1, k)
        for mem in bp:
            x.bp = mem
            with torch.autocast("cuda", enabled=False):
                ctx = R.context(m, x, f.t, True, seed)
            y, v = R.predict(
                m, S.multiply(ctx, 4), g, switch, tuple(a.repeat_interleave(n, dim=0) for a in noise), steps=4
            )
            contexts.append((y, v))
    result = []
    truth = int(x.z["packed"][t, c])
    for y, v in contexts:
        lp = S.probe(y, v, probe)[:, c]
        hit = lp.argmax(-1) == truth
        mse = (y[:, c] - x.p[t, c].float()).square().mean(1)
        result.append(torch.stack([mse, hit.float()], 1).view(2, 2, 2))
    return torch.stack(result, 1).cpu().numpy(), eligible


def summary():
    q = dict(np.load(ROOT / "exact_cross.npz"))
    out = {}
    for key in ["change", "stable", "occluded", "all"]:
        ix = (q["groups"] == key) if key != "all" else (q["w"] > 0)
        x = q["y"][ix].astype(float).mean(1)
        d = {}
        for j, k in enumerate(["mse", "hit"]):
            a, b, c, e = x[:, :, :, j].reshape(len(x), 4).T
            for z, u in [
                ("both", a),
                ("mamba", b),
                ("world", c),
                ("neither", e),
                ("spatial_gain", a - b),
                ("belief_gain", a - c),
                ("rescue", b - e),
            ]:
                d[k + "_" + z] = u
        d.update(legal=q["legal"][ix], all_legal=q["all_legal"][ix])
        out[key] = estimates(q["w"][ix], d)
        print(
            key,
            [
                (k, np.round(out[key][k], 5))
                for k in ("hit_both", "hit_world", "hit_mamba", "hit_neither", "hit_belief_gain", "hit_rescue")
            ],
        )
    (ROOT / "exact_cross.json").write_text(json.dumps(out, indent=1) + "\n")


@torch.no_grad()
def run():
    gpu_check()
    torch.cuda.set_per_process_memory_fraction(0.56)
    m, h, *_ = E.models(E.OUT / "final_1800.pt")
    probe = S.load_reader(S.READER, S.CK, DEV)
    rows = dict(np.load(ROOT / "spatial.npz"))
    tic = time.monotonic()
    packs = []
    for w in np.unique(rows["w"]):
        if w % 6 == 0:
            gpu_check()
        path = RUN / f"exact_cross{w}.npz"
        if not path.exists():
            x = data(int(w), m)
            e = MM.Experience(x, x.z)
            priors = [E.beliefs(m, x, e, read=r)[0] for r in [True, False]]
            items = []
            for j, i in enumerate(np.flatnonzero(rows["w"] == w)):
                t, c = rows["meta"][i, :2]
                y, ts = grade(m, x, h, probe, priors, int(t), int(c), 1203217 + int(w) * 40 + j * 3)

                # i is available in at least one of (i-1,i) and (i,i+1). Test both at percept t-1.
                def available(r):
                    r0 = r.clamp(0, e.n - 2)
                    ok = (r >= 0) & (r <= e.n - 2) & e.ok[r0]
                    return ok & ((r + 1 <= int(t) - 1 - 5) | (e.life[r0] < e.lives[int(t) - 1]))

                ok = available(ts) | available(ts - 1)
                items.append(dict(y=y, legal=float(ok.any()), all_legal=float(ok.all())))
            np.savez(path, **{k: np.stack([item[k] for item in items]) for k in items[0]})
        packs.append(dict(np.load(path)))
        if w % 12 == 0:
            print(
                w, round(time.monotonic() - tic, 2), int(torch.cuda.max_memory_allocated() / 2**20), flush=True
            )
    d = {k: np.concatenate([r[k] for r in packs]) for k in packs[0]}
    a = d["y"][:, :, 0]
    ref = rows["sc"][:, :, [0, 8], :2]
    print("repeat", abs(a - ref).max(), np.mean(a[..., 1] != ref[..., 1]))
    np.savez_compressed(ROOT / "exact_cross.npz", w=rows["w"], groups=rows["key"], **d)
    summary()


if __name__ == "__main__":
    run()
