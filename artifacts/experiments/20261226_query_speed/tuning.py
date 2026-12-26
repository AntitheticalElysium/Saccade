"""Tune over the exact same sightings using the live machine only while idle.

The local dispatch is controlled explicitly. Every chosen configuration
must pass the literal answer and gradient tests, in addition to timing.
"""

from base import AS, DIR, WORLD, torch
import numpy as np, json
from contextlib import ExitStack, contextmanager
from unittest.mock import patch
import check_local as t
from gpu_checks import interval

FWD = AS._recall
SRC = AS._sources


class Launch:
    def __init__(self, source, sizes):
        self.source, self.sizes = source, sizes

    def __getitem__(self, grid):
        def go(*args, **kw):
            if self.source is SRC:
                b, w = self.sizes["sum"]
                args = (*args[:-1], b)
            else:
                b, w = self.sizes["adj" if kw.get("BACK") else "fwd"]
                kw["BLOCK"] = b
            kw.update(num_warps=w, num_stages=2)
            return self.source[grid](*args, **kw)

        return go


def install(use, sizes=None):
    if sizes is None:
        sizes = json.loads((DIR / f"tune_{WORLD}.json").read_text())["selected"]
    use(AS, "_recall", Launch(FWD, sizes))
    use(AS, "_sources", Launch(SRC, sizes))


@contextmanager
def config(sizes):
    with ExitStack() as x:
        install(lambda obj, name, q: x.enter_context(patch.object(obj, name, q)), sizes)
        yield


def fixture(m, ck, L, B, delta=0):
    st = t.take_ck(ck, m, list(range(B)))
    n = len(st.slots)
    stop = st.t - delta
    seq = torch.arange(stop - L, stop, device="cuda")
    time = seq[None].expand(B, -1).contiguous()
    lane = torch.arange(B, device="cuda")[:, None].expand(B, L).contiguous()
    pos = t.position(st, seq)
    world = st.world[:, seq]
    life = st.life[:, seq]
    args = [lane, time, pos, world, life]
    old = m.denoiser.place
    store, where, spans, pair = st.candidates(*(a.flatten(0, 1) for a in args), stop)
    active = spans[:, 1].sum()
    print("inputs", L, B, stop, active.item(), "per cell", float(active) / (n * L * B))
    # Real store contents, synthetic hidden states with the correct shape.
    Q = B * L * n
    z = torch.randn(Q, 256, device="cuda")
    st.rekey(old.fields, stop)
    p = old.ask(z)
    tensors = tuple(
        x.detach().contiguous()
        for x in (
            *p,
            st.key.flatten(0, 2),
            st.kin.flatten(0, 1),
            st.value[0].flatten(0, 2),
            store,
            where,
            spans,
            pair,
            st.quality.flatten(),
        )
    )
    return tensors, dict(
        TLEN=L,
        NEW=L - 8,
        NS=n,
        H=4,
        T=64,
        NT=4,
        M=128,
        NM=16,
        D=16,
        PAIR=pair.shape[-1],
        WIDE=p[-1].shape[-1],
        TABLE=pair.ndim == 3,
    )


def launch(tensors, a):
    y, c, r, e, l = tensors[:5]
    q, h, _ = c.shape
    cells = q // a["TLEN"] * a["NEW"]
    dev = y.device
    out = y.new_empty(q, h, 16)
    seen = torch.empty_like(l)
    lse = torch.empty_like(e)
    grad = tuple(torch.empty_like(t) for t in (y, c, r, e, l))
    edges = y.new_empty(cells, a["NEW"], 2 * h)
    dest = torch.full((cells, a["NEW"]), -1, dtype=torch.int32, device=dev)
    dt, dm, dv = [y.new_empty((cells, x)) for x in (64, 128, 16)]
    go, gs = torch.randn_like(out), torch.randn_like(seen)
    gs[:, :, a["PAIR"] + 2 :] = 0

    def fwd(b, w):
        return FWD[(q,)](
            *tensors, out, seen, lse, *([None] * 9), **a, BACK=False, BLOCK=b, num_warps=w, num_stages=2, enable_fp_fusion=False
        )

    def adj(b, w):
        return FWD[(q,)](
            *tensors, out, seen, lse, go, gs, *grad, edges, dest, **a, BACK=True, BLOCK=b, num_warps=w, num_stages=2, enable_fp_fusion=False
        )

    def sum_(b, w):
        return SRC[(cells,)](
            y,
            c,
            go,
            edges,
            dest,
            dt,
            dm,
            dv,
            *(a[k] for k in ("NEW", "NS", "H", "T", "NT", "M", "NM", "D")),
            b,
            num_warps=w,
            num_stages=2,
            enable_fp_fusion=False,
        )

    fwd(16, 4)
    adj(16, 4)
    sum_(16, 4)
    return dict(fwd=(fwd, [out, seen, lse]), adj=(adj, grad), sum=(sum_, [dt, dm, dv]))


def run_clock(m, ck, length, batch, delta, choices):
    x, a = fixture(m, ck, length, batch, delta)
    ops = launch(x, a)
    log = {}
    for section, (op, values) in ops.items():
        op(16, 4)
        ref = [v.clone() for v in values]
        log[section] = {}
        for b, w in choices[section]:
            try:
                k = op(b, w)
                timing = interval(lambda: op(b, w), n=9, m=1)
                err = max(float((r - y).norm() / r.norm().clamp(min=1e-12)) for r, y in zip(ref, values))
                if err > 0.001:
                    print("invalid", section, b, w, err)
                    continue
                log[section][f"{b},{w}"] = dict(time=timing, drift=err, reg=k.n_regs, spills=k.n_spills)
            except Exception as ex:
                print("invalid", section, b, w, str(ex)[:140])
        op(16, 4)
        print(section, sorted([(round(row["time"][1], 3), k) for k, row in log[section].items()])[:8])
        del ref
    return log


def winner(measured):
    selected = {}
    for key in ("fwd", "adj", "sum"):
        common = set.intersection(*(set(z[key]) for z in measured))
        avg = {k: np.mean([u[key][k]["time"][1] for u in measured]) for k in common}
        best = min(common, key=avg.get)
        if avg[best] > 0.98 * avg["16,4"]:
            best = "16,4"
        selected[key] = list(map(int, best.split(",")))
    return selected


def main():
    import test_asking as test

    t.dev = torch.device("cuda")
    torch.manual_seed(20261226)
    spec = [(4, 1), (4, 2), (8, 1), (8, 2), (8, 4), (16, 2), (16, 4), (16, 8), (32, 4), (32, 8), (64, 8)]
    choices = {k: spec for k in ("fwd", "adj", "sum")}
    w, mo, f, cfg, ck = t.load()
    with torch.no_grad():
        measurements = [run_clock(w, ck, *shape, choices) for shape in [(72, 8, 0), (72, 4, 348), (264, 2, 0)]]
    selected = winner(measurements)
    print("selection", selected)
    test.A = AS
    with config(selected):
        for table in [True, False]:
            test.test_recall_is_the_formula(table)
    (DIR / f"tune_{WORLD}.json").write_text(
        json.dumps(dict(selected=selected, trials=measurements), indent=1, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
