"""Same reports, question and state at disappearance. Use different neural evidence only thereafter."""

import json, sys, gc, time
from unittest.mock import patch
from base30 import (
    C,
    B,
    D,
    F,
    E,
    R,
    TR,
    HERE,
    OLD,
    RUN,
    GPU,
    torch,
    np,
    sha,
    save,
    check,
)
import develop30 as A
import curve29 as Q
import physical29 as J
from score29 import result

PROBES = {
    "dev": (2, 3, 4, 5),
    "probe": (136, 137, 138, 139),
    "separate": (134, 135, 140, 141),
}
ALTS = ("full", "deny", "other", "fresh", "no_moments")


def items(g, j, selected, pose):
    ticks, ids, s, c, cut, target, _, pix, ego = J.items(g, j)
    last = {}
    for n, row in enumerate(ids):
        last[(int(cut[n]), int(row[0]), int(row[1]))] = n
    distinct = np.zeros(len(ids), bool)
    if last:
        distinct[list(last.values())] = True
    isolated = np.array(
        [not pix[selected[a:b]][:, :, who].any() for a, b, who in zip(cut, ticks, ids)],
        bool,
    )
    for a, b, who in zip(cut, ticks, ids):
        assert not pix[a : b + 1, who].any()
    true, depth = J.raw(g)
    local = J.RAYS[c] * depth[j, s, c, None]

    def start(p):
        pts = p[s, :2] + J.turn(p[s, 2], local[..., :2])
        return pts[:, 0] - pts[:, 1]

    return (
        ticks,
        s,
        cut,
        start(pose),
        target,
        J.norm(start(true[j])),
        distinct,
        isolated,
    )


def fork(initial, k, w, z, strength, cut, t, axis):
    # Independent forward and backward evaluation of each alternative.
    all_h = np.repeat(initial[None], len(z), 0)

    def mask(i):
        return (cut <= i) & (i < t)

    for i in range(np.min(cut), np.max(t)):
        active = mask(i)
        if not active.any():
            continue
        r = (
            z[:, i, None].swapaxes(-1, -2)
            - (all_h[:, active] @ k[i].T) * strength[:, i, None, None, :]
        )
        all_h[:, active] += r @ (k[i] * w**2)
    u = np.einsum("lxij,xj->lxi", all_h, axis)
    back = np.repeat(axis[None], len(z), 0)
    accum = np.zeros_like(u)
    for i in range(np.max(t) - 1, np.min(cut) - 1, -1):
        active = mask(i)
        if not active.any():
            continue
        delta = (back[:, active] * w**2) @ k[i].T
        accum[:, active] += delta @ z[:, i]
        back[:, active] -= (delta * strength[:, i, None, :]) @ k[i]
    alt = accum + np.einsum("xij,lxj->lxi", initial, back)
    peak = np.max(abs(alt - u))
    assert peak < 1e-8, peak
    return u, peak


def spatial(g, j, selected, pose, field, w=None, z=None, gains=None, k=None):
    ticks, s, cut, raw, centers, rays, distinct, iso = items(g, j, selected, pose)
    vec = J.dates[s[:, 0]] - J.dates[s[:, 1]]
    base = field[0]
    start = np.einsum("rij,rj->ri", base[cut], vec)
    end = np.einsum("rij,rj->ri", base[ticks], vec)
    point = dict(original=np.zeros_like(start), held=start, end=end)
    alt = {}
    peak = 0
    if len(ticks):
        d = distinct
        if z is not None:
            modified, peak = fork(
                base[cut[d]], k, w, z, gains, cut[d], ticks[d], vec[d]
            )
        else:
            modified = np.einsum("lrij,rj->lri", field[:, ticks[d]], vec[d])
        err = float(np.max(abs(modified[0] - end[d])))
        assert err < 1e-4, (g, j, err)
        peak = max(peak, err)
        for name, x in zip(ALTS[1:], modified[1:]):
            alt[name] = x
    else:
        for name in ALTS[1:]:
            alt[name] = start
    out = {}

    def stats(tag, v):
        out[tag] = np.asarray([len(v), v.sum()])

    for target, ref in [("objects", centers), ("rays", rays)]:
        for case, offset in point.items():
            val = abs(J.norm(raw + offset) - ref)
            stats("all_" + target + "_" + case, val)
            stats("distinct_" + target + "_" + case, val[distinct])
            stats("isolated_" + target + "_" + case, val[iso])
            stats("both_" + target + "_" + case, val[iso & distinct])
        for case, offset in alt.items():
            value = abs(J.norm(raw[distinct] + offset) - ref[distinct])
            stats("distinct_" + target + "_" + case, value)
            stats("both_" + target + "_" + case, value[iso[distinct]])
    return out, peak


@torch.no_grad()
def measurement(model, head, arm, seq):
    data = C.block([(g, j, "poor", 28439) for g, j in seq])
    h = Q.without_drawing(model, head, arm, data, ("fresh", "no_moments"))
    old = head.predict
    new = []
    strength = []

    def watch(*args, **kw):
        y = old(*args, **kw)
        new.append(y.z)
        strength.append(y.gain)
        return y

    epochs = []
    fields = []
    for name in ALTS:
        new.clear()
        strength.clear()
        with patch.object(head, "predict", watch):
            y, _ = R.recovered(head, arm, data, h, name)
        if name == "full":
            assert torch.equal(h["field"], y)
        fields.append(y.cpu().double().numpy())
        if head.mode == "active":
            epochs.append(
                [torch.cat(v, 1).cpu().double().numpy() for v in (new, strength)]
            )
    dates = B.clock(torch.arange(1001, device=C.DEV)).double().cpu().numpy()
    weights = F.spectrum(head.power).double().cpu().numpy()
    rows = []
    gaps = []
    for ii, (g, j) in enumerate(seq):
        p = data[1]["pose"][ii].cpu().numpy().astype(float)
        sel = data[1]["selected"][ii].cpu().numpy().astype(int)
        vec = np.asarray(fields)[:, ii]
        if g < 6:
            with np.load(
                RUN / "evaluation-dev" / LABEL / f"poor-{g}-{j}.npz"
            ) as stored:
                assert np.array_equal(stored["pose"], p)
                alias = np.stack([stored["field_" + k] for k in ALTS])
                delta = float(np.max(abs(alias - vec)))
                assert delta < 1.0e-4, (g, j, delta)
                gaps.append(delta)
        if head.mode == "active":
            z, a = [np.stack([u[ii] for u in v]) for v in zip(*epochs)]
            keys = dates[sel] - dates[:, None]
            vals, err = spatial(g, j, sel, p, vec, weights, z, a, keys)
        else:
            vals, err = spatial(g, j, sel, p, vec)
        gaps.append(err)
        rows.append(vals)
    return rows, max(gaps)


def compare(tab):
    out = {}
    for kind in ("objects", "rays"):
        a = out[kind] = {}
        for cut in ("all", "distinct", "isolated", "both"):
            v = a[cut] = {}
            for other in ("held", "original") + (
                ALTS[1:] if cut in ("distinct", "both") else ()
            ):
                v[other] = result(
                    tab[cut + "_" + kind + "_end"], tab[cut + "_" + kind + "_" + other]
                )
    return out


def trial(family, armname):
    global LABEL
    LABEL = family + "-" + armname
    assert GPU
    TR.pin_kernels()
    model, head, arm, pin = A.model(family + ".json", armname)
    answer = dict(model=pin, code=sha(__file__), judge=sha(J.__file__), groups=PROBES)
    tic = time.monotonic()
    for case, groups in PROBES.items():
        C.load.cache_clear()
        region = RUN / "recheck" if case == "separate" else C.RECORDS
        summary = []
        peak = 0
        with patch.object(C, "RECORDS", region):
            seq = [(g, j) for g in groups for n in range(2) for j in range(n, 24, 2)]
            for i in range(0, 96, 2):
                check()
                rows, gap = measurement(model, head, arm, seq[i : i + 2])
                peak = max(peak, gap)
                summary.extend(rows)
                if i % 24 == 0:
                    print(
                        LABEL,
                        case,
                        i,
                        round(time.monotonic() - tic, 2),
                        peak,
                        flush=True,
                    )
        table = {k: np.stack([r[k] for r in summary]) for k in summary[0]}
        if case == "dev":
            idx = np.array([(g - 2) * 24 + j for g, j in seq])
            with np.load(RUN / f"dev-{LABEL}-poor.npz") as archive:
                err = max(
                    np.abs(
                        table[cut + "_objects_end"] - archive[cut + ":full_later"][idx]
                    ).max()
                    for cut in ("all", "distinct", "isolated")
                )
                assert err < 1.0e-4, err
                peak = max(peak, err)
        name = RUN / f"late_pairs_{LABEL}_{case}.npz"
        np.savez(name, **table, order=np.array(seq))
        out = answer[case] = dict(summary=compare(table), agreement=peak, raw=sha(name))
        print(
            LABEL,
            case,
            "centers",
            out["summary"]["objects"]["distinct"]["held"]["difference"],
            flush=True,
        )
        save("earlier_pairs_" + LABEL, answer)
        gc.collect()


if __name__ == "__main__":
    for k in sys.argv[2:]:
        trial(sys.argv[1], k)
