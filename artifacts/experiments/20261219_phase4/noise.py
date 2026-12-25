"""Check target-free frequency in shortcut training by code and by arithmetic."""

from fractions import Fraction as F
from fresh import ROOT
from saccade.model import shortcut_levels
import torch, json

mask = torch.arange(16) % 4 == 0
g = torch.Generator().manual_seed(1981)
z = [shortcut_levels((16, 65536), 8, mask, "cpu", g)[0] for _ in range(2)]
q = F(3, 4) * F(1, 8) ** 2 + F(1, 4) * F(7, 12) ** 2
r = dict(
    frames=z[0].numel(),
    both=float(((z[0] + z[1]) == 0).float().mean()),
    first=float((z[0] == 0).float().mean()),
    exact=str(q),
)
assert abs(r["both"] - float(q)) < 0.001
(ROOT / "noise.json").write_text(json.dumps(r, indent=1) + "\n")
