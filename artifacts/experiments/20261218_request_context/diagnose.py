"""Two checks added after the locked tests (not in PLAN.md).
previous: the previous run's readers, loaded through this evaluation, reproduce that run's saved predictions on its
          test world 120 (hard labels, focus MSE, frame MSE, unrelated cells).
frame:    per-cell error on the ordinary frame with the largest MSE gap (world 273, step 3474), and the store there."""

import sys
import evaluate as E
import numpy as np
from evaluate import torch, S, base, data, device, memory


def previous(m, read, nets, w=120):
    old = np.load(E.D.OLD / "run" / f"test_{w}.npz")
    x = data(w)
    device(x)
    x.model = m
    names = {"prev_capable": "capable", "prev_no_belief": "no_belief", "prev_capable_off": "capable_off"}
    for bind, table in [(False, {k: E.PRESENT[k] for k in names}), (True, {"prev_capable": E.RECALL["prev_capable"]})]:
        recs = [E.pack(m, read, nets, x, part, bind, l0, table) for l0, part in enumerate(S.parts(x, S.candidates(x, bind), bind))]
        g = "b" if bind else "p"
        cols = old[g + "_arms"].tolist()
        for i, a in enumerate(recs[0][1]):
            for fld in ("hard", "mse", "allmse", "hits_all"):
                same = np.array_equal(np.concatenate([r[0][fld] for r in recs])[:, i], old[g + "_" + fld][:, cols.index(names[a[:-1]] + a[-1])])
                print("previous", w, g, a, fld, same, flush=True)


def frame(m, read, nets, w=273, t=3474):
    seen, probe = [], S.probe
    S.probe = lambda p, v, r: seen.append(p.float().cpu()) or probe(p, v, r)
    x = data(w)
    device(x)
    x.model = m
    order = ["empty", "refine0", "refine1", "request_context0", "request_context1", "softmax_no_belief0", "softmax_no_belief1"]
    table = {k: E.PRESENT[k] for k in ("empty", "refine", "request_context", "softmax_no_belief")}
    for l0, part in enumerate(S.parts(x, S.candidates(x, False), False)):
        row = [i for i, r in enumerate(part) if r[0] == "ordinary" and r[1] == t]
        if row:
            break
    seen.clear()
    E.pack(m, read, nets, x, part, False, l0, table)
    seen.pop()  # scorepack probes the truth last
    preds = {}
    for k, p in enumerate(seen):
        n = p.shape[0] // len(part)
        preds.setdefault(order[k % len(order)], []).extend(p[d * len(part) + row[0]] for d in range(n))
    truth = x.p[t].float().cpu()
    err = {a: torch.stack([(q - truth).square().mean(-1) for q in v]).mean(0).numpy() for a, v in preds.items()}
    f = memory(x, np.array([t]))
    count, age = f.count.cpu().numpy(), f.age.float().cpu().numpy()
    print("frame", w, t, "sightings per cell min/median/max", count.min(), np.median(count), count.max(),
          "age median", np.median(age), "share older than 1000 steps %.3f" % (age > 1000).mean())
    for a, e in err.items():
        print(f"{a:20} frame mse {e.mean():.4f} cells over 0.1: {(e > 0.1).sum()} of {len(e)}")
    rc, em = (torch.stack(preds[a]).mean(0).norm(dim=-1) for a in ("request_context0", "empty"))
    print("mean norm: truth %.2f empty %.2f request_context %.2f" % (truth.norm(dim=-1).mean(), em.mean(), rc.mean()))


if __name__ == "__main__":
    with torch.no_grad():
        m = base()
        read = S.load_reader(S.READER, S.CK, E.DEV)
        nets = E.nets_for(False)
        {"previous": previous, "frame": frame}[sys.argv[1]](m, read, nets)
