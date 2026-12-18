"""Preserve the independent resampling units and paired fit decisions in git. Raw readouts stay local."""

from pathlib import Path
import numpy as np

root = Path(__file__).resolve().parent
out = {}
for tag in ["predictions", "timing", "actual_draws"]:
    d = np.load(root / f"{tag}.npz")
    for k in d.files:
        v = d[k]
        if tag == "actual_draws" and k.endswith(("_loss", "_pred")):
            # Preserve labels only at the scored locations. Also keep the corresponding latent loss there.
            v = np.where(d["mask"][:, None], v, 0)
        if v.ndim == 5 and tag != "actual_draws":
            v = v.mean(3, keepdims=True, dtype=np.float64)
        out[tag + "__" + k] = v
np.savez_compressed(root / "paired.npz", **out)
