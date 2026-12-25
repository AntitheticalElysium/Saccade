"""Crossover on new worlds. Within each contrast, hold denoiser, priors, history, poses, noise and earlier gaze fixed.
The historical frames are run through the active spatial path. No memory is injected into the original selector."""

import sys
import worlds
from saccade import data as D

if sys.modules.get("replay") is D.RP:
    del sys.modules["replay"]
sys.path.insert(0, str(worlds.STUDY))
from replay import MM, E, R, DEV, M, T, torch, np, SEED, gen, data, todev, ROOT, RUN, gpu_check
from grade import estimates
import time, json


def altered(den, q):
    old = den.place.inject

    def hook(i, h, r):
        if q == "direct":
            return old(i, h, r)
        v = r.clone()
        if q == "cut":
            v[:, :, 81:90] = 0
        elif q == "end":
            v[:, -1, 81:90] = 0
        return old(i, h, v)

    den.place.inject = hook


def compare(m, x, h, ts, pri, source, protocol):
    # Full temporal context, immutable measured peripheral record, with all eligible past places available.
    den = m.denoiser
    where = todev(ts).long()
    n, l = ts.shape
    assert np.all(ts[:, 0] >= x.d["first"][ts[:, -1]])
    past = R.records(x, m, where.flatten()).view(n, l, 81, -1)
    fix = x.fix[where]
    pos = x.pos[where]
    uid = torch.ones_like(where)
    valid = uid.bool()
    age = todev(x.z["life"])[where]
    assert (age == age[:, :1]).all()
    with T.autocast(DEV, m.cfg):
        mem = m.belief.memory(pri[where]), past
        rng = gen(SEED + x.world * 7 + l)
        if protocol == "flow":
            levels = [
                M.shortcut_levels(where.shape, 8, torch.zeros(n, dtype=torch.bool, device=DEV), DEV, rng)
                for _ in range(2)
            ]
            sc = [v[0] for v in levels]
            code = tuple(M.shortcut_code(a, b, 8) for a, b in levels)
        else:
            sc = [torch.full_like(where, 7), torch.full_like(where, 7)]
            sc[1][:, -1] = 0
            code = [M.shortcut_code(a, 3, 8) for a in sc]
            code[1][:, -1] = M.shortcut_code(0, 2, 8)
            code = tuple(code)
        tau = [a.float() / 8 for a in [sc[0], sc[1], sc[0]]]
        truth = [z[where].float() for z in (x.p, x.g, x.v)]

        def noisy(z, t):
            a = M._bcast(t, z)
            return z * a + (1 - a) * torch.randn(z.shape, device=DEV, generator=rng)

        noise = tuple(noisy(z, t) for z, t in zip(truth, tau))
        answers = []
        if source == "p3":
            pl = MM.WorldReads(h, den, [(x, u) for u in ts], fix)
        for mode in ["direct", "cut", "end"] if protocol != "flow" else ["direct", "cut"]:
            if source in ["ap1", "padded"]:
                assert (ts[:, 0] == 0).all()

                # Pad at the start for PlaceRun's required snapshot. Leave no prefix write uncommitted.
                def pad(z, c=0):
                    return torch.cat([torch.full_like(z[:, :8], c), z], 1)

                pp = pad(pos)
                ff = pad(fix, 1)
                uu = pad(uid)
                vv = pad(valid)
                tm = pad(where)
                if source == "ap1":
                    pl = M.PlaceRun(den.place, den.place.empty(n, 8, DEV), pp, tm, ff, uu, vv, 8)
                else:
                    pl = MM.WorldReads(h, den, [(x, np.r_[np.full(8, -1), u]) for u in ts], ff)
                pl.scale = pad(0.1 + 0.9 * tau[0])
                args = (
                    tuple(pad(q) for q in noise),
                    tuple(pad(q) for q in code),
                    pad(x.prev[where], -1),
                    tuple(pad(z) for z in mem),
                    ff,
                    uu,
                    vv,
                    pl,
                )
            else:
                pl.reads = {}
                args = (noise, code, x.prev[where], mem, fix, uid, valid, pl)
                pp = pos
            altered(den, mode)
            try:
                out = den(*args, pos=pp)
            finally:
                del den.place.inject
            yp = tuple(y[:, -l:] for y in out)
            if mode == "direct":
                reference = yp
            if mode == "end":
                assert torch.equal(yp[0], reference[0]) and torch.equal(yp[2], reference[2])
            keep = slice(8, None) if protocol == "flow" else slice(-1, None)
            err = [
                ((y.float() - z).square().flatten(2).mean(2) * (0.9 * t + 0.1))[:, keep].mean(1)
                for y, z, t in zip(yp, truth, tau)
            ]
            # mean error over predicted probe details with paired illumination
            g = yp[1][:, -1]
            fv = truth[2][:, -1]
            cells = M.window(fix[:, -1])
            mu, scale = m.pixels(m.tsp.reconstruct(g, fv, cells), fv, cells)
            act = M.cell_pixels(M.crop(x.rgb[where[:, -1]], fix[:, -1]))
            ll = M.pixel_nll(mu, scale, act).float().mean((1, 2))
            delta = (yp[0].float() - reference[0].float())[:, keep].square().flatten(1).mean(1)
            answers.append(torch.stack(err + [ll, delta], 1))
        return torch.stack(answers, 1).cpu().numpy()


def summary():
    z = dict(np.load(ROOT / "routing.npz"))
    out = {}
    for key in ["p3", "native", "p3later", "p3return", "p3change"]:
        idx = np.isfinite(z[key]).all((1, 2))
        record = z[key][idx]
        scores = {}
        for j, k in enumerate(["physical", "fine", "light", "nll", "changed"]):
            scores[k] = record[:, 0, j].astype(float)
            scores[k + "_cut"] = record[:, 1, j].astype(float)
            scores[k + "_difference"] = scores[k + "_cut"] - scores[k]
            if record.shape[1] > 2:
                scores[k + "_now"] = record[:, 2, j].astype(float) - scores[k]
        result = estimates(z["w"][idx], scores)
        w = np.random.default_rng(9245).multinomial(
            len(record), np.full(len(record), 1 / len(record)), size=10000
        )
        for k in ["physical", "fine", "nll"]:
            base = scores[k]
            pct = 100 * (w @ scores[k + "_difference"]) / (w @ base)
            result[k + "_pct"] = [
                100 * scores[k + "_difference"].mean() / base.mean(),
                *np.quantile(pct, [0.025, 0.975]),
            ]
        out[key] = result
        print(key, len(record), result["fine_pct"], result["physical_pct"], result["nll_pct"])
    (ROOT / "routing.json").write_text(json.dumps(out, indent=1) + "\n")


@torch.no_grad()
def run():
    gpu_check()
    torch.cuda.set_per_process_memory_fraction(0.58)
    MM.WorldReads.CAP = 125000
    m, h, *_ = E.models(E.OUT / "final_1800.pt")
    ss = np.load(ROOT / "sites.npz")["sites"]
    rows = []
    tic = time.monotonic()
    for w in np.unique(ss["w"]):
        if w % 5 == 0:
            gpu_check()
        path = RUN / f"cross{w}.npz"
        if not path.exists():
            x = data(int(w), m)
            row = dict(w=w)
            t = np.arange(32)[None]
            assert int(x.z["life"][31]) == int(x.z["life"][0])
            for k, source in [("native", "ap1"), ("p3", "p3")]:
                row[k] = compare(m, x, h, t, x.bp, source, "flow")[0]
            actual = E.beliefs(m, x, MM.Experience(x, x.z))[0]
            for key, tag in [("p3later", "32"), ("p3return", "return"), ("p3change", "change")]:
                a = ss[(ss["w"] == w) & (ss["tag"] == tag)]
                if not len(a):
                    row[key] = np.full((3, 5), np.nan)
                    continue
                idx = int(a[0]["t"])
                row[key] = compare(m, x, h, np.arange(idx - 8, idx + 1)[None], actual, "p3", "patch")[0]
            np.savez(path, **row)
        rows.append(dict(np.load(path)))
        if w % 12 == 0:
            print(
                w, round(time.monotonic() - tic, 2), int(torch.cuda.max_memory_allocated() / 2**20), flush=True
            )
    np.savez_compressed(ROOT / "routing.npz", **{k: np.stack([v[k] for v in rows]) for k in rows[0]})
    summary()


if __name__ == "__main__":
    run()
