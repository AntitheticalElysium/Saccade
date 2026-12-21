"""Full-history matched sampling for the two writer continuations."""

from live import *
from analyse import avg
from functools import partial
import writer

reference_panel = panel.SpatialRun


def interface(name, age=True):
    class Access(Live):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw, new=0, kind=name)

        def compute(self, x, s):
            if age:
                return super().compute(x, s)
            raise ValueError("age applies to all")

    return Access


def score(m, x, o, cases, read, kind):
    panel.SpatialRun = reference_panel if kind == "original" else interface(kind)
    a = panel.sample(m, x, o, cases, read, ["on"])["on"]
    assert np.isfinite(a).all()
    return a


def replay(m, x, o, L=128, step="context", diagnostic=False):
    # Two temporal layers of window four. Use the same eight actual historical frames and noise
    # across adjacent scored chunks; no duplicate writes. Pure context mode is the live committed writer.
    w = 24 * x.g + x.j
    n = x.n
    c, per = panel.data([x], 0, n)
    gen = torch.Generator(device=dev).manual_seed(733003 + w)
    if step == "context":
        tau = torch.ones_like(c["reward"]) * 0.875
        codes = tuple(torch.full_like(c["action"], M.shortcut_code(7, 3, 8)) for _ in range(2))
        xs = M.context_noise(per.parts(), 0.875, gen)
    else:
        assert n % 128 == 0
        xs, codes, r = writer.corrupted(per.parts(), w, 0, False)
        tau = r[0]
    db = o.db.overlay()
    db.rows["sensory"] = torch.zeros_like(db.rows["sensory"])
    db.rows["quality"] = torch.zeros((1, n), device=dev)
    record = m.record.zero(1, dev)
    prior = None
    err = torch.zeros(4, 2, device=dev, dtype=torch.float64)
    for u in range(0, n, L):
        end = min(u + L, n)
        row = slice(max(u - 8, 0), end)
        sl = slice(u, end)
        rin, after = m.record.scan(per.p[:, sl], c["first"][:, sl], record)
        record = after[:, -1].clone()
        context = rin if u == 0 else torch.cat([prior, rin], 1)
        prior = rin[:, -8:].clone()
        ts = np.arange(row.start, end)[None]
        local = db.overlay()
        local.t = end
        local.rows = {k: v[:, :end] for k, v in db.rows.items()}
        h = Live(m, local, [x], ts, per.fix[:, row], new=end - u, kind="ramp")
        h.scale = 0.9 * tau[:, row] + 0.1

        def run(hook):
            with T.autocast(dev, m.cfg):
                m.denoiser(
                    tuple(v[:, row] for v in xs),
                    tuple(v[:, row] for v in codes),
                    c["prev_action"][:, row],
                    (m.belief.memory(o.bp[:, row]), context),
                    per.fix[:, row],
                    c["episode"][:, row],
                    c["valid"][:, row],
                    place=hook,
                    pos=c["position"][:, row],
                )

        run(h)
        assert h.fired == [0, 1, 2, 3]
        if diagnostic:

            def capture(i, y):
                if i % 2 == 0:
                    v = (
                        m.denoiser.place.value(i // 2, y[:, u - row.start :, : M.NT], per.fix[:, sl])
                        .unflatten(-1, (82, 16))[:, :, m.visual.slots]
                        .half()
                        .float()
                    )
                    b = db.rows["sensory"][:, sl, :, i // 2].float()
                    err[i // 2, 0] += (b - v).square().sum()
                    err[i // 2, 1] += v.square().sum()
                return y

            run(capture)
        del h, after
    return NS(db=db, bp=o.bp), (err[:, 0] / err[:, 1].clamp_min(1.0e-9)).sqrt().cpu().numpy()


@torch.no_grad()
def measure():
    start()
    reader = panel.judge.load_reader(panel.judge.READER, encode.CK, dev)
    entry = dict(np.load(ROOT / "cases.npz"))
    for name in ["ramp", "reference"]:
        raw = torch.load(cache / name / "final.pt", weights_only=False, mmap=True, map_location="cpu")
        assert raw["k"] == 411
        m, _ = load("joint", 4, raw, training=False)
        m.requires_grad_(False)
        folder = cache / "eval" / name
        folder.mkdir(parents=True, exist_ok=True)
        tic = time.monotonic()
        for w in range(216, 312):
            dest = folder / f"{w}.npz"
            if dest.exists():
                continue
            g, j = divmod(w, 24)
            x = fixed_lane(g, j, panel.HIST)
            last = entry["t"][entry["world"] == w].max()
            # Selection in this panel excluded alternate origins entirely.
            with np.load(panel.HIST / f"meta{g}.npz") as metadata:
                assert metadata["anchor"][j, : last + 1].all()
            live = panel.history(m, [x], visual=True, L=256)
            rec = {}
            rec["independent"] = score(m, x, live, entry, reader, "reference")
            if name == "ramp":
                current, echo = replay(m, x, live, diagnostic=w < 240)
                rec["scored"] = score(m, x, current, entry, reader, "projection")
                rec["echo"] = echo
                del current
            if w < 240 and name == "reference":
                rec["native"] = score(m, x, live, entry, reader, "original")
                xp = fixed_lane(g, j, panel.HIST, 768)
                o = NS(db=live.db.overlay(), bp=live.bp[:, :768])
                o.db.t = 768
                o.db.rows = {k: v[:, :768] for k, v in o.db.rows.items()}
                _, rec["echo"] = replay(m, xp, o, step="training", diagnostic=True)
            np.savez_compressed(dest, **rec)
            del live
            if w % 4 == 0:
                print(
                    "measured",
                    name,
                    w,
                    round(time.monotonic() - tic, 2),
                    round(torch.cuda.max_memory_allocated() / 2**30, 2),
                    flush=True,
                )
        del m
        gc.collect()
        torch.cuda.empty_cache()
    grade()


def grade():
    case = np.load(ROOT / "cases.npz")
    raw = {}
    results = {}
    for name in ["ramp", "reference"]:
        parts = [dict(np.load(cache / "eval" / name / f"{w}.npz")) for w in range(216, 312)]
        raw[name + "_echo"] = np.stack([d["echo"] for d in parts[:24]])
        results[name + "_echo"] = raw[name + "_echo"].mean(0).tolist()
        for k in ["independent", "scored"] if name == "ramp" else ["independent", "native"]:
            y = np.concatenate([d[k] for d in parts if k in d]).astype(float)
            raw[name + "_" + k] = y
    for key, ref in [
        ("ramp_scored", "reference_independent"),
        ("ramp_independent", "reference_independent"),
        ("ramp_scored", "ramp_independent"),
        ("reference_native", "reference_independent"),
    ]:
        v = raw[key]
        d = raw[ref][: len(v)]
        total = 24 if key == "reference_native" else 96
        w = units(total)
        tab = {}
        for g in ["change", "stable", "ordinary", "occluded", "sleep"]:
            sel = case["kind"][: len(v)] == g
            ids = case["world"][: len(v)][sel] - 216
            agg = lambda x: np.bincount(ids, x, minlength=total)
            n = agg(np.ones(len(ids)))
            j = 2 if g in ("ordinary", "sleep") else 0
            a, b = agg(v[sel, j]), agg(d[sel, j])
            if j == 2:
                o = dict(
                    mean=float(a.sum() / b.sum() - 1), ci=np.percentile((w @ a) / (w @ b) - 1, [2.5, 97.5])
                )
            else:
                o = avg(a - b, n, w)
            tab[g] = dict(n=len(ids), current=a.sum() / n.sum(), ref=b.sum() / n.sum(), difference=o)
        print(
            key,
            ref,
            [
                (k, round(t["difference"].get("mean", t["difference"].get("value")) * 100, 3))
                for k, t in tab.items()
            ],
            flush=True,
        )
        results[key + "-vs-" + ref] = tab
    np.savez_compressed(here / "adapted.npz", **raw)
    save("adapted", results)


if __name__ == "__main__":
    if "grade" in sys.argv:
        grade()
    else:
        measure()
