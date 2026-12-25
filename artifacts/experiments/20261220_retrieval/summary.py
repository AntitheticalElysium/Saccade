"""Extra numerical checks for the report. All quantities recomputable from saved diagnostics."""

from pathlib import Path
import json, numpy as np, torch

P = Path(__file__).resolve().parent


def run():
    z = np.load(P / "pressure.npz")
    s = np.load(P / "spatial.npz")
    d = {}
    for tag in ("change", "occluded", "stable"):
        mask = s["key"] == tag
        x = s["meta"][mask]
        d[tag] = dict(
            median=float(np.median(x[:, 2])),
            worlds=len(np.unique(s["w"][mask])),
            cases=len(x),
            median_agree=np.median(x[:, 6] / x[:, 2]),
            mean_agree=np.mean(x[:, 6] / x[:, 2]),
            last_agree=np.mean(x[:, 4] == x[:, 5]),
            competing=np.mean(x[:, 6] + x[:, 7] < x[:, 2]),
        )
    ck = torch.load(
        P.parent / "20261218_memory_in_belief/run/final_1800.pt",
        weights_only=False,
        map_location="cpu",
        mmap=True,
    )
    sigma = ck["harmoniser"]["log_sigma"].exp().numpy()
    w = ck["belief"]["read.out.weight"].double() @ ck["belief"]["read.v.weight"].double()
    energy = torch.linalg.svdvals(w).square()
    d["directions90"] = int((energy.cumsum(0) < 0.90 * energy.sum()).sum()) + 1
    ref = np.load(P.parent / "20261219_belief_audit/binding.npz")
    d["weight_error"] = float(abs(ref["1800_any_match"] - z["mass"]).max())
    assert d["weight_error"] < 1.0e-8
    for tag, use in [
        ("all", np.ones(len(z["w"]), bool)),
        ("conflict", z["conflict"]),
        ("compatible", ~z["conflict"]),
    ]:
        y = {k: z[k][use] for k in z.files}
        g = y["good_gradient"][:, 0].sum(1)
        t = y["total_gradient"][:, 0].sum(1)
        assert (t > 0).all()
        med = lambda a: float(np.median(a))
        d[tag] = dict(
            n=len(g),
            candidates=med(y["n"]),
            eligible=med(y["ng"]),
            fraction=med(y["ng"] / y["n"]),
            mass_best=med(y["mass"].max(-1)),
            absolute_gradient_share=med(g / t),
            total=med(t),
            addressed=med(g),
            g4_g1=med(y["norm"][:, 3] * sigma[0] / (y["norm"][:, 0] * sigma[3])),
            focal_ratio=med(y["norm"][:, 1] / y["norm"][:, 0]),
            cosine=med(y["sim"]),
            two_draw_cosine=med(y["drawsim"]),
        )
    (P / "sizes.json").write_text(json.dumps(d, indent=1) + "\n")
    print(d["directions90"], d["conflict"])


if __name__ == "__main__":
    run()
