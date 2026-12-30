"""The same old pair, scored as a vector in the final observer's frame and as an invariant distance."""

import sys, time, gc, json
from unittest.mock import patch
from base30 import C, D, E, TR, torch, np, sha, save, HERE, RUN, GPU, check
import physical29 as J
import curve29 as Q
import oldpair30 as O
import develop30 as A
from score29 import result


def estimate(g, j, p0, h0):
    t, ids, s, c, cut, centerdist, _, _, ego = J.items(g, j)
    last = {}
    for n, w in enumerate(ids):
        last[(int(cut[n]), int(w[0]), int(w[1]))] = n
    use = np.asarray(list(last.values()), dtype=int)
    t, s, c, cut, centerdist, ego = (v[use] for v in (t, s, c, cut, centerdist, ego))
    p = p0.astype(float)
    h = h0.astype(float)
    true, depth = J.raw(g)
    local = J.RAYS[c] * depth[j, s, c, None]

    def delta(x):
        return x[:, 0] - x[:, 1]

    def pts(path):
        return path[s, :2] + J.turn(path[s, 2], local[..., :2])

    def face(x):
        return J.turn(-p[t, 2], x)

    def y(path, X):
        return J.turn(-path[t, 2], delta(X))

    xray = pts(p)
    observed = delta(xray)
    rawcam = delta(p[s, :2])
    exact = y(true[j], pts(true[j]))
    sample = y(true[j], true[j, s, :2])
    center = delta(ego)
    assert np.allclose(J.norm(center), centerdist)

    def shift(times):
        A = J.dates[s] - J.dates[t, None]
        change = np.einsum("ncd,nkd->nkc", h[times], A)
        x = delta(xray + change - p[t, None, :2])
        d = np.einsum("ncd,nd->nc", h[times], delta(J.dates[s]))
        assert np.allclose(x, d + observed, atol=1.0e-9)
        return d

    out = {}
    for alt, corr in (
        ("original", np.zeros_like(observed)),
        ("held", shift(cut)),
        ("end", shift(t)),
    ):
        for cat, pred, tar in [
            ("rays", face(observed + corr), exact),
            ("objects", face(observed + corr), center),
            ("camera", face(rawcam + corr), sample),
        ]:
            e = J.norm(pred - tar)
            r = abs(J.norm(pred) - J.norm(tar))
            assert np.all(e + 1.0e-8 >= r)
            # Decomposition e^2 = (difference in lengths)^2 + 2*a*b*(1-cos theta).
            ang = 2 * (J.norm(pred) * J.norm(tar) - (pred * tar).sum(-1))
            assert np.max(abs(e * e - r * r - ang), initial=0.0) < 1.0e-6
            for name, q in (
                ("directional", e),
                ("length", r),
                ("square", e * e),
                ("angle_square", ang),
                ("length_square", r * r),
            ):
                out[cat + "_" + name + "_" + alt] = [len(q), q.sum()]
    return out


def table(records):
    return {k: np.asarray([a[k] for a in records]) for k in records[0]}


@torch.no_grad()
def study(label):
    proof = json.load(open(HERE / ("earlier_pairs_" + label + ".json")))
    assert proof["code"] == sha(O.__file__)
    model = None
    tic = time.monotonic()
    report = dict(model=proof["model"], code=sha(__file__))
    if GPU:
        TR.pin_kernels()
        family, name = label.split("-")
        model, head, arm, stamp = A.model(family + ".json", name)
        assert stamp == proof["model"]
    for panel, groups in O.PROBES.items():
        if panel != "dev" and not GPU:
            continue
        src = RUN / f"late_pairs_{label}_{panel}.npz"
        assert sha(src) == proof[panel]["raw"]
        with np.load(src) as inp:
            reference = dict(inp)
        order = [(int(g), int(j)) for g, j in reference["order"]]
        C.load.cache_clear()
        source = C.RECORDS if panel != "separate" else RUN / "recheck"
        records = []
        with patch.object(C, "RECORDS", source):
            if panel == "dev":
                for g, j in order:
                    with np.load(
                        RUN / "evaluation-dev" / label / f"poor-{g}-{j}.npz"
                    ) as v:
                        assert (
                            json.loads(str(v["header"]))["checkpoint"] == proof["model"]
                        )
                        records.append(estimate(g, j, v["pose"], v["field_full"]))
            else:
                for f in range(0, 96, 2):
                    check()
                    seq = order[f : f + 2]
                    d = C.block([(g, j, "poor", 28439) for g, j in seq])
                    hist = Q.without_drawing(model, head, arm, d)
                    for i, (g, j) in enumerate(seq):
                        records.append(
                            estimate(
                                g,
                                j,
                                d[1]["pose"][i].cpu().numpy(),
                                hist["field"][i].cpu().numpy(),
                            )
                        )
        pairs = table(records)
        diff = max(
            float(
                abs(
                    pairs[obj + "_length_" + k] - reference["distinct_" + obj + "_" + k]
                ).max()
            )
            for k in ("held", "original", "end")
            for obj in ("objects", "rays")
        )
        assert diff < 0.0001, diff
        response = report[panel] = dict(peak=diff)
        for cat in ("rays", "objects", "camera"):
            rec = response[cat] = {}
            for name in (
                "directional",
                "length",
                "square",
                "angle_square",
                "length_square",
            ):
                key = cat + "_" + name + "_"
                rec[name] = {
                    k: result(pairs[key + "end"], pairs[key + k])
                    for k in ("held", "original")
                }
            print(
                label,
                panel,
                cat,
                "cm",
                *[
                    np.round(np.array(rec[k]["held"]["difference"]) * 100, 2)
                    for k in ("directional", "length")
                ],
                round(time.monotonic() - tic, 1),
                flush=True,
            )
    save(("line_" if GPU else "proof_line_") + label, report)


if __name__ == "__main__":
    for key in sys.argv[1:]:
        study(key)
        gc.collect()
