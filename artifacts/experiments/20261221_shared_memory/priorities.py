"""Audit the learned successor gates, using exactly the same prior sightings as the categorical intervention."""

import salience as L
import torch, json
import torch.nn.functional as F
import numpy as np

C = L.R / "run"


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    names = [("gated", 53782)] + [
        (model, s) for model in ("state", "state+positive") for s in (53782, 53783, 53784)
    ]
    weights = [torch.load(C / f"{k}_{s}.pt", map_location="cpu", weights_only=True) for k, s in names]
    tags = [f"{k}_{s}" for k, s in names]
    vals = []
    for g in range(37, 41):
        meta = np.load(L.layout.RUN / f"meta{g}.npz")
        idx, t = np.where(meta["valid"] & ~meta["first"])
        src = np.load(C / f"features{g}.npy", mmap_mode="r")
        out = []
        for k, i in [("strength", t), ("forget", t - 1)]:
            x = F.layer_norm(torch.from_numpy(src[idx, i, 0]).float(), (256,))
            w, b = [torch.cat([d[k + "." + s] for d in weights], 0) for s in ["weight", "bias"]]
            v = F.logsigmoid(F.linear(x, w, b))
            out.append(v.reshape(24, 5000, -1))
        vals.append(torch.stack(out, 3))
    a = torch.cat(vals, 0).permute(2, 0, 1, 3).contiguous().numpy()
    reference = np.load(C / "gated_terms.npz")["gate"]
    print("archived check", float(abs(a[0] - reference).max()), flush=True)
    np.testing.assert_allclose(a[0], reference, atol=0.00015, rtol=0.0001)
    L.run(a, ["uniform", *tags], "priorities")
    old = json.loads((L.R / "salience.json").read_text())
    cur = json.loads((L.R / "priorities.json").read_text())
    for k in old:
        assert old[k]["n"] == cur[k]["n"] and abs(old[k]["learned"]["mean"] - cur[k][tags[0]]["mean"]) < 1e-6
    results = {}
    for i, name in enumerate(tags):
        s, f = a[i].astype(float).transpose(2, 0, 1)
        results[name] = dict(
            strength_mean=np.exp(s).mean(),
            strength_median=np.median(np.exp(s)),
            retention_after_world=np.median(np.exp(f.sum(1))),
        )
    (L.R / "retention.json").write_text(json.dumps(results, indent=1) + "\n")


if __name__ == "__main__":
    main()
