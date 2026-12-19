"""Check the crossover with identical masked prefix, timing and tensor layout on both sides."""

from history import ROOT, E, torch, data, compare, gpu_check, np
from grade import estimates
import json


@torch.no_grad()
def run():
    gpu_check()
    torch.cuda.set_per_process_memory_fraction(0.52)
    m, h, *_ = E.models(E.OUT / "final_1800.pt")
    z = dict(np.load(ROOT / "routing.npz"))
    out = []
    for w in z["w"]:
        if w % 12 == 0:
            gpu_check()
        x = data(int(w), m)
        out.append(compare(m, x, h, np.arange(32)[None], x.bp, "padded", "flow")[0])
    a = np.stack(out)
    np.savez_compressed(ROOT / "matched.npz", w=z["w"], padded=a)
    results = {}
    for j, key in enumerate(["coarse", "fine"]):
        b = a[:, :, j].astype(float)
        v = z["native"][:, :, j].astype(float)
        weights = np.random.default_rng(75431).multinomial(len(a), np.full(len(a), 1 / len(a)), 10000)
        u = {
            "p3_cut_vs_direct": (b[:, 1], b[:, 0]),
            "native_cut_vs_direct": (v[:, 1], v[:, 0]),
            "p3_direct_vs_native_direct": (b[:, 0], v[:, 0]),
            "p3_cut_vs_native_direct": (b[:, 1], v[:, 0]),
        }
        res = {}
        for name, (x, y) in u.items():
            pct = ((weights @ x) / (weights @ y) - 1) * 100
            res[name] = [100 * (x.mean() / y.mean() - 1), *np.percentile(pct, [2.5, 97.5])]
        res["interaction"] = estimates(z["w"], {"difference": (b[:, 1] - b[:, 0]) - (v[:, 1] - v[:, 0])})[
            "difference"
        ]
        results[key] = res
        print(key, res, flush=True)
    (ROOT / "match.json").write_text(json.dumps(results, indent=1) + "\n")


if __name__ == "__main__":
    run()
