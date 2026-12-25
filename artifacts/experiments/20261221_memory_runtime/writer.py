"""Matched training-corruption screen on the same live causal histories. No optimization."""

from common import *
import inspect
import store as ref
from cohorts import eligible

modes = ["reference", "scored", "ramp", "both", "isolated", "context", "noage", "empty"]
code = (
    inspect.getsource(segment)
    .replace("starts, ends, soft", "starts, ends, soft, bias")
    .replace("zs = z[:, :soft]", "if bias is not None: z=z+bias[:,None]\n        zs = z[:, :soft]")
)
assert "bias[:,None]" in code
exec(code)


class Deposit(SpatialRun):
    def __init__(self, m, db, xs, ts, fix, src, level, start, mode, bias):
        super().__init__(m, db, xs, ts, fix, how="deny" if mode == "empty" else "on")
        self.src, self.level, self.offset, self.mode, self.bias = src, level, start, mode, bias
        if mode != "empty":
            self.val = src.view(-1, 4, 16)
        if mode == "noage":
            for i, j, idx, col, clock, end in self.parts:
                clock[:, 0] = math.log(50.0)

    def part(self, q, null, kv, vv, idx, col, clock, end):
        shift = self.bias[idx // N, self.i] if self.mode in ["both", "ramp"] else None
        return segment(q, null, kv, vv, self.head.clock(clock), idx, col, None, end, self.head.soft, shift)

    def __call__(self, i, x):
        if self.mode == "empty":
            return x
        self.i = s = i // 2
        if i % 2 == 0 and self.mode not in ("reference", "noage", "isolated"):
            v = self.mem.value(s, x[:, :, : M.NT], self.fix)
            sl = slice(self.offset, self.offset + x.shape[1])
            self.src[:, sl, :, s] = v.unflatten(-1, (82, 16))[:, :, self.head.slots].half()
            if self.mode in ("both", "ramp"):
                w = self.level
                if self.mode == "both":
                    with torch.autocast("cuda", enabled=False):
                        w = w * self.mem.weight(s, v)
                self.bias[sl, s] = w.log()
        return super().__call__(i, x)


def corrupted(x0, world, draw, deploy):
    k = 8
    B, T = x0[0].shape[:2]
    torch.manual_seed(810728 + world * 16 + draw)
    # Sample both fine and coarse shortcut steps. Random row group by 128-step block.
    boot = torch.tensor([((world + draw + u) % 4) == 0 for u in range(T // 128)], device=dev)
    levels = [M.shortcut_levels((T // 128, 128), k, boot, dev) for _ in range(2)]
    lv = [tuple(y.reshape(B, T) for y in group) for group in levels]
    if deploy:
        lv = [(torch.full_like(a, 7), torch.full_like(b, 3)) for a, b in lv]
    code = tuple(M.shortcut_code(s, e, k) for s, e in lv)
    tau = M._parts(tuple(a.float() / k for a, b in lv))
    noise = tuple(torch.randn_like(t) for t in x0)
    return tuple((1 - M._bcast(t, x)) * n + M._bcast(t, x) * x for t, x, n in zip(tau, x0, noise)), code, tau


@torch.no_grad()
def one(m, x, draw, L):
    w = x.g * 24 + x.j
    # A single origin is used in this paired subset. No respawn flag is read.
    x.z["anchor"][:] = True
    x.ix = index(x.z)
    o = panel.history(m, [x], visual=True, L=128, limit=L)
    r = o.db.rows
    c, per = panel.data([x], 0, L)
    pad = r["first"]
    rin, _ = m.record.scan(m.record.input(per.p, per.g, per.fix), pad, m.record.zero(1, dev))
    base = per.parts()
    out = {}
    changes = {}
    noisy, code, tau = corrupted(base, w, draw, False)
    deploy, dc, dt = corrupted(base, w, draw, True)
    hist = {}
    for mode in modes:
        src = r["sensory"].clone() if mode in ("reference", "noage") else torch.zeros_like(r["sensory"])
        bias = torch.zeros(L, 4, device=dev)
        errs = []
        for start0 in range(0, L, 128):
            sl = slice(start0, start0 + 128)

            def apply(xcode, tag, kind):
                handler = Deposit(
                    m,
                    o.db,
                    [x],
                    np.arange(start0, start0 + 128)[None],
                    per.fix[:, sl],
                    src,
                    (tau[0] * 0.9 + 0.1)[0, sl],
                    start0,
                    kind,
                    bias,
                )
                with T.autocast(dev, m.cfg):
                    return m.denoiser(
                        tuple(a[:, sl] for a in xcode),
                        tuple(u[:, sl] for u in tag),
                        c["prev_action"][:, sl],
                        (m.belief.memory(o.bp[:, sl]), rin[:, sl]),
                        per.fix[:, sl],
                        r["life"][:, sl],
                        c["valid"][:, sl],
                        place=handler,
                        pos=r["pos"][:, sl],
                    )

            if mode == "context":
                apply(deploy, dc, "context")
            if mode == "isolated":

                class Capture:
                    def __call__(self, i, h):
                        if not i % 2:
                            v = m.denoiser.place.value(i // 2, h[:, :, : M.NT], per.fix[:, sl])
                            src[:, sl, :, i // 2] = v.unflatten(-1, (82, 16))[:, :, m.visual.slots].half()
                        return h

                with T.autocast(dev, m.cfg):
                    m.denoiser(
                        tuple(a[:, sl] for a in noisy),
                        tuple(u[:, sl] for u in code),
                        c["prev_action"][:, sl],
                        (m.belief.memory(o.bp[:, sl]), rin[:, sl]),
                        per.fix[:, sl],
                        r["life"][:, sl],
                        c["valid"][:, sl],
                        place=Capture(),
                        pos=r["pos"][:, sl],
                    )
            pred = apply(noisy, code, "reference" if mode == "context" else mode)
            parts = [
                M._bcast(0.9 * t[:, sl] + 0.1, y) * (a.float() - y[:, sl]).square()
                for a, t, y in zip(pred, tau, base)
            ]
            errs.append(
                torch.cat(
                    [
                        parts[0].mean(-1),
                        parts[1].mean((-1, -2), keepdim=False)[:, :, None],
                        parts[2].mean(-1, keepdim=True),
                    ],
                    -1,
                )
                .cpu()
                .numpy()[0]
            )
        out[mode] = np.concatenate(errs)
        assert np.isfinite(out[mode]).all()
        if mode in ["reference", "scored", "isolated", "context"]:
            hist[mode] = src.float()
    for a, b in [("scored", "isolated"), ("scored", "reference"), ("context", "reference")]:
        e = hist[a] - hist[b]
        changes[a + "-" + b] = (
            torch.stack([e.square().mean((0, 2, 4)).sqrt()[0], hist[b].square().mean((0, 2, 4)).sqrt()[0]], 1)
            .cpu()
            .numpy()
        )
    return out, changes, tau[0][0].cpu().numpy()


def masks(j, L):
    layout.RUN = panel.HIST
    x = layout.lane(9, j)
    d, t = layout.inventory(x)
    avail = eligible(x, d)
    onset = x["sleeping"] & ~np.roll(x["sleeping"], 1)
    return {
        k: y[:L]
        for k, y in dict(
            change=avail & t["witness"],
            occluded=avail & t["occluded"] & t["stable"],
            stable=avail & t["stable"],
            onset=onset,
        ).items()
    }


def grade():
    files = [dict(np.load(cache / f"raw_{j}_{u}.npz")) for j in range(24) for u in range(3)]
    ws = units(24)
    y = {k: np.stack([f[k] for f in files]) for k in files[0]}
    results = {}
    raw = {}
    common = y["tau"]
    valid = np.ones_like(common, dtype=bool)
    for name, sel in [
        ("p", valid),
        ("g", valid),
        ("empty_start", common == 0),
        ("strong", common >= 0.75),
        ("onset", y["onset"]),
        *[(k, y[k]) for k in ("change", "occluded", "stable")],
    ]:
        row = {}
        den = sel.reshape(24, -1).sum(1)
        for key in modes:
            f = y[key]
            now = f[:, :, 81] if name == "g" else f[:, :, :81].mean(2) if sel.ndim == 2 else f[:, :, :81]
            numer = np.where(sel, now, 0).reshape(24, -1).sum(1, dtype=float)
            raw[name + "_" + key] = numer
            if key == "reference":
                base = numer
            row[key] = dict(
                mse=float(numer.sum() / den.sum()),
                relative=float(numer.sum() / base.sum() - 1),
                ci=np.percentile((ws @ numer) / (ws @ base) - 1, [2.5, 97.5]).tolist(),
                n=int(den.sum()),
            )
        results[name] = row
        print(name, [round(100 * r["relative"], 3) for r in row.values()], flush=True)
    results["first_frame_basis_only"] = {
        k: np.mean(y[k][:, :, 0] / y[k][:, :, 1], axis=0).tolist()
        for k in ["scored-isolated", "scored-reference", "context-reference"]
    }
    save("writer_scores", results)
    np.savez_compressed(here / "writer_pairs.npz", **raw)


def run():
    start()
    m = panel.getarm("joint")
    tic = time.monotonic()
    L = 768
    for j in range(24):
        gt = masks(j, L)
        for u in range(3):
            dest = cache / f"raw_{j}_{u}.npz"
            if dest.exists():
                continue
            a, b, t = one(m, lane(9, j, panel.HIST, L), u, L)
            np.savez(dest, **a, **b, **gt, tau=t)
        print("world", j, round(time.monotonic() - tic, 2), flush=True)
    grade()


if __name__ == "__main__":
    run()
