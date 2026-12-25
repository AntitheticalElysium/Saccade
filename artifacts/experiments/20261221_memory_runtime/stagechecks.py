"""Synchronized sensor, controller and gradient checks. Identical seeds and exposure schedule."""

from pathlib import Path
import torch, numpy as np, json

R = Path(__file__).resolve().parent
C = R / "run"


def read(k):
    return json.loads((R / (k + ".json")).read_text())


def view(k, which):
    return torch.load(C / (k + "_" + which + ".pt"), map_location="cpu", weights_only=True)


def compare(key, ref):
    x, y = view(key, "grads"), view(ref, "grads")
    assert set(x) == set(y)
    z, w = view(key, "trace"), view(ref, "trace")
    different = (z["fix"] != w["fix"]).any(2).float()
    a, b = read(key), read(ref)
    assert a["ids"] == b["ids"]
    dist = {}
    for part in ("", "movement.", "assoc.", "denoiser.", "perception.", "visual.", "belief."):
        n, d = 0, 0
        for p in y:
            if p.startswith(part):
                n += float((x[p] - y[p]).float().square().sum())
                d += float(y[p].float().square().sum())
        dist[part or "all"] = np.sqrt(n / max(1e-20, d))
    return dict(
        gradient=dist,
        fixation=float(different.mean()),
        first=float(different[:, :64].mean()),
        matched=bool(torch.equal(z["fix"], w["fix"])),
        quality=np.array([s["quality"] for s in a["history"]]).mean(0).tolist(),
        identical=all(torch.equal(x[j], y[j]) for j in x),
        same_steps=(z["labels"] == w["labels"] and z["steps"] == w["steps"]),
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    out = {}
    for a, b in [
        ("guard", "clean"),
        ("fused", "guard"),
        ("poly", "fused"),
        ("poly", "clean"),
        ("mirror", "poly"),
        ("reduced", "packcheck"),
        ("packcheck", "poly"),
        ("poly", "nativecheck"),
    ]:
        if not all((C / f"{k}_grads.pt").exists() for k in (a, b)):
            continue
        z = compare(a, b)
        print(a, b, round(z["gradient"]["all"], 7), round(z["fixation"], 6), z["first"], z["identical"])
        out[a + "-vs-" + b] = z
    (R / "changes.json").write_text(json.dumps(out, indent=1) + "\n")
