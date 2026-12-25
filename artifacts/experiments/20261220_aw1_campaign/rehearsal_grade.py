import numpy as np
from frozen_grade import A, J, softmax, write


def main():
    d = {}
    for mode in ["direct", "endpoint"]:
        for arm in ["fixed", "spread", "dense"]:
            a = mode + "_" + arm
            y = np.stack([np.load(A / f"run/{a}{s}.npz")["scores"] for s in [9217, 9218]])
            d[a] = softmax(y.sum(-1).astype(float) / 0.125, axis=-1)
    pairs = [(f"{m}_spread", f"{m}_" + k) for m in ("endpoint", "direct") for k in ("fixed", "dense")]
    pairs.extend([("direct_" + k, "endpoint_" + k) for k in ("fixed", "dense", "spread")])
    out = {x + "_vs_" + y: {} for x, y in pairs}
    paired = {}
    for k in ["visual", "joint", "visual_return", "death", "changed", "reward", "pay", "expert", "zombie"]:
        v, keep = J.E.metrics[k]
        deltas = np.stack([((d[x] - d[y]) * v[None]).sum(-1) for x, y in pairs])
        est = J.E.grouped(keep, deltas.mean(1).T)
        paired[k] = deltas.mean(1)[:, keep].T.astype("f")
        paired[k + "_ids"] = J.E.ep[keep]
        for ix, name in enumerate(out):
            out[name][k] = dict(delta=est[ix].tolist(), fits=deltas[ix][:, keep].mean(1).tolist())
    write("rehearsal_scores", out)
    for k, v in out.items():
        print(k, *[round(v[q]["delta"][0], 6) for q in ("visual", "joint", "changed", "death", "pay")])
    np.savez_compressed(A / "rehearsal_results.npz", pairs=np.array(list(out)), **paired)


if __name__ == "__main__":
    main()
