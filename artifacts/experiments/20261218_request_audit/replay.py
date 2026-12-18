"""Paired frozen physical predictions and renderer diagnostics. No label or alternative pixels enter the model."""

import sys
import time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import evaluate as E
import reader as R
from evaluate import S, torch, np, T, DEV, SLOT

ROOT = Path(__file__).resolve().parent
RUN = ROOT / "run"


def records():
    d = [dict(np.load(RUN / f"events{g}.npz")) for g in range(9, 13)]
    return {k: np.concatenate([r[k] for r in d]) for k in d[0]}


def splits(x, ts):
    groups = []
    pending = []
    size = 0
    for j, t in enumerate(ts):
        cost = int(x.d["amount"][t].sum())
        if pending and cost + size > 290000:
            groups.append(pending)
            pending = []
            size = 0
        pending.append(j)
        size += cost
    if pending:
        groups.append(pending)
    return groups


def prepare(x, ts, seed, draws=4):
    return (
        R.memory(x, ts),
        R.context(x.model, x, torch.tensor(ts, device=DEV), True, seed),
        S.randoms(ts, x.world, draws),
    )


def project(x, t, y, pred, lit, hits):
    fixed = x.p[t].float()
    alt = y
    d = pred - fixed
    axis = alt - fixed

    def coord(slots):
        diff = d[:, slots]
        z = axis[:, slots]
        gap = z.square().mean((1, 2)).clamp(min=1e-8)
        dot = (z * diff).mean((1, 2))
        err = diff.square().mean((1, 2))
        return torch.stack([err, dot / gap, err - dot.square() / gap.clamp(min=1e-8), gap], 1)

    return torch.cat(
        (
            coord(x.slots),
            d.square().mean((1, 2))[:, None],
            d[:, 63:].square().mean((1, 2))[:, None],
            (lit - x.v[t].float()).square().mean(-1, keepdim=True),
            hits.float()[:, None],
        ),
        1,
    ).float()


def restore(net, mode):
    if mode == "identity":
        net.output.copy_(net.backup)
        del net.backup


def setup(net, mode):
    if mode == "identity":
        net.backup = net.output.clone()
        net.output.copy_(torch.eye(16, device=DEV)[None, None] / net.H)


class Instrument(R.Hooks):
    start = 0

    def __init__(self, *args, **kw):
        super().__init__(*args, **kw)
        self.which = Instrument.start
        Instrument.start += 1

    def __call__(self, i, x):
        if (Instrument.control == "first" and self.which > 0) or (
            Instrument.control == "later" and self.which == 0
        ):
            return x
        return super().__call__(i, x)


def observe(m, read, nets, x, ts, raw, seed, anchor=False):
    f, ctx, noise = prepare(x, ts, seed)
    with T.autocast(DEV, m.cfg):
        alt, _ = m.perception.periphery(torch.as_tensor(raw, device=DEV))
    alt = alt.half().float()
    cls = torch.tensor(x.z["packed"][ts], device=DEV)
    clear = torch.tensor(x.truth["clear"][ts, :63], device=DEV)
    base = R.memory(x, ts)
    fixed = {k: S.static(base, k) for k in ("empty", "mean", "latest")}
    width = max(1, min(4, 300000 // max(len(f.evt), 1)))
    out = {}
    for j, h in enumerate(nets["request_context"]):
        fixed[f"latest_adapter{j}"] = torch.einsum("cdj,dkj->cdk", fixed["latest"], h.output.float().sum(1))
    if not anchor:
        width = max(1, min(4, 620000 // max(len(f.evt), 1)))
    for lo in range(0, 4, width):
        n = min(width, 4 - lo)
        c = S.multiply(ctx, n)
        g = S.expand(f, n)
        eps = tuple(z[lo * len(ts) : (lo + n) * len(ts)] for z in noise)
        for name in [
            "empty",
            "mean",
            "latest_adapter0",
            "latest_adapter1",
            "latest",
            "refine",
            "request_context",
            "no_belief",
            "softmax_no_belief",
            "off",
            "first",
            "later",
            "identity",
        ]:
            trained = name not in fixed
            weights = nets.get(name, nets["request_context"]) if trained else [None]
            for j, h in enumerate(weights):
                k = name + str(j) if trained else name
                Instrument.start = 0
                Instrument.control = name
                if h is not None:
                    setup(h, name)
                with T.autocast(DEV, m.cfg):
                    if h is not None:
                        h.inputs(g, off=name == "off")
                    pred, light = R.predict(
                        m, c, g, h, eps, None if trained else fixed[name].repeat(n, 1, 1), 4
                    )
                if h is not None:
                    restore(h, name)
                    g.heads = []
                    g.blend = []
                assert Instrument.start == 4
                hard = S.probe(pred, light, read).argmax(-1)
                hits = ((hard == cls.repeat(n, 1)) & clear.repeat(n, 1)).sum(1)
                vals = project(x, g.t, alt.repeat(n, 1, 1), pred, light, hits)
                out.setdefault(k, []).append(vals.view(n, len(ts), -1))

    scores = torch.stack([torch.cat(val) for val in out.values()], 2).permute(1, 2, 0, 3).cpu().numpy()
    assert np.isfinite(scores).all()
    return dict(score=scores, arms=np.array(list(out)), den=clear.sum(1).cpu().numpy())


def anchor_check(x, nets, m, read, tab):
    j = np.flatnonzero(tab["world"] == 273)[0]
    t = tab["t"][j]
    for idx, part in enumerate(S.parts(x, S.candidates(x, False), False)):
        ts = np.array([r[1] for r in part])
        if t in ts:
            slot = np.flatnonzero(ts == t)[0]
            break
    r = observe(
        m,
        read,
        nets,
        x,
        ts,
        np.broadcast_to(tab["alt"][j], (len(ts), 63, 63, 3)).copy(),
        1120000 + 273 * 50 + idx,
        True,
    )
    old = dict(np.load(E.RH.RUN / "test_273.npz"))
    row = np.flatnonzero(old["p_t"] == t)[0]
    checks = []
    for i, k in enumerate(r["arms"]):
        name = k if k in old["p_arms"] else "request_context_" + k
        if name not in old["p_arms"]:
            continue
        target = old["p_allmse"][row, list(old["p_arms"]).index(name)]
        diff = np.abs(r["score"][slot, i, :, 4] - target).max()
        checks.append(diff)
        if diff > 1e-5:
            print(k, diff, r["score"][slot, i, :, 4], target)
    print("anchor", t, idx, len(part), len(checks), max(checks))
    assert max(checks) < 1.0e-5
    return dict(score=r["score"][[slot]], arms=r["arms"], den=r["den"][[slot]])


@torch.no_grad()
def main():
    m = R.base()
    read = S.load_reader(S.READER, S.CK, DEV)
    nets = E.nets_for(False)
    R.Hooks = Instrument
    table = records()
    smoke = "--smoke" in sys.argv
    tic = time.monotonic()
    todo = [273, 216, 239] if smoke else [273] + [w for w in range(216, 312) if w != 273]
    todo = [w for w in todo if smoke or not (RUN / f"scored{w}.npz").exists()]
    if not todo:
        return
    with ThreadPoolExecutor(1) as pool:
        task = pool.submit(R.data, todo[0])
        for p, w in enumerate(todo):
            x = R.device(task.result())
            if p + 1 < len(todo):
                task = pool.submit(R.data, todo[p + 1])
            x.model = m
            ix = np.flatnonzero(table["world"] == w)
            if w == 273:
                rec = anchor_check(x, nets, m, read, table)
            else:
                parts = []
                for j, rows in enumerate(splits(x, table["t"][ix])):
                    chosen = ix[rows]
                    parts.append(
                        observe(
                            m, read, nets, x, table["t"][chosen], table["alt"][chosen], 4500000 + w * 30 + j
                        )
                    )
                rec = {
                    key: np.concatenate([e[key] for e in parts]) if key != "arms" else parts[0][key]
                    for key in parts[0]
                }
            t = table["t"][ix]
            rec.update(
                t=t,
                world=table["world"][ix],
                tag=table["tag"][ix],
                sleep=x.z["sleeping"][t],
                light=x.z["light"][t],
                visible=x.allowed[t].sum(-1),
                sources=x.d["amount"][t].sum(-1),
            )
            print(
                w,
                len(ix),
                round(time.monotonic() - tic, 1),
                round(torch.cuda.max_memory_allocated() / 2**20),
                flush=True,
            )
            if w == 273:
                print(
                    list(zip(rec["arms"].tolist(), np.round(rec["score"][0, :, :, 1].mean(-1), 3).tolist()))
                )
            if not smoke:
                tmp = RUN / f"tmp{w}.npz"
                np.savez_compressed(tmp, **rec)
                tmp.replace(RUN / f"scored{w}.npz")
            del x


if __name__ == "__main__":
    main()
