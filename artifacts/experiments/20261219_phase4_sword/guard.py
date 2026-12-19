"""Convert the illustrative 1% total budget to single-group relative changes at AP1's saved EMA."""

from pathlib import Path
import torch, json

p = Path(__file__).resolve().parent
d = torch.load(
    p.parents[1] / "saccade_ap1/p1_world1/ckpt_10.pt", weights_only=False, map_location="cpu", mmap=True
)["model"]
s = d["harmoniser.log_sigma"].double().exp()
v = d["harmoniser.mu"].double()
g = v / s
total = (g + s.log1p()).sum()
res = dict(
    sigma=s.tolist(),
    ema=v.tolist(),
    scaled=g.tolist(),
    harmonised=float(total),
    percent_for_one_percent_of_total=(total / g).tolist(),
)
(p / "guard.json").write_text(json.dumps(res, indent=1) + "\n")
