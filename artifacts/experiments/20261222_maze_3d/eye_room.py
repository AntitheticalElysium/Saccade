"""How much can a sharp look add? The detail each cell loses at the periphery's acuity (3 x 3 per 7 x 7 cell), on held-out frames of
the mazes and of Craftax: data only, no model. An eye can only repay where the coarse view hides something. (eye_room.txt)
    PYTHONPATH=<this folder> python -P eye_room.py"""
import numpy as np, torch, torch.nn.functional as F
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
def stats(name, frames, rows, sel=None):
    x = torch.as_tensor(frames).float()                                  # [n, 63, 63, C]
    C = x.shape[-1]; c = x[:, :7 * rows].reshape(len(x), rows, 7, 9, 7, C).permute(0, 1, 3, 5, 2, 4).reshape(-1, C, 7, 7)
    low = torch.round(F.adaptive_avg_pool2d(c, 3))
    up = F.interpolate(low, size=7, mode="bilinear", align_corners=False)  # the best simple guess from the coarse view
    lost = (c - up).square().mean((2, 3)); total = c.sub(x.mean((0, 1, 2))[None, :, None, None]).square().mean((2, 3))
    for tag, ch in (("colour", slice(0, 3)), ("depth", slice(3, 4))):
        if ch.start >= C: continue
        l, t = lost[:, ch].mean(1), total[:, ch].mean(1)
        rms = l.sqrt(); print(f"{name:26s}{tag:8s} lost {100 * float(l.sum() / t.sum()):5.1f}% of the variance | detail per cell (of 255): median {float(rms.median()):5.1f}, 90th {float(rms.quantile(.9)):5.1f} | cells with visible detail (> 5): {100 * float((rms > 5).float().mean()):4.0f}% | in the 9 best cells of a frame: {100 * float((l.view(len(x), -1).topk(9).values.sum(1) / l.view(len(x), -1).sum(1).clamp(min=1e-6)).mean()):3.0f}% of it")
rng = np.random.default_rng(0)
for size in (9, 15):
    out = []
    for g in (2, 3, 4, 5):
        for e in torch.load(ROOT / f"artifacts/maze_v1/shard-{g:06d}.pt", weights_only=False, mmap=True)["episodes"]:
            if e["size"] == size: out.append(e["observations"][np.sort(rng.integers(0, 1001, 20))].numpy())
    f = np.concatenate(out); stats(f"maze {size} x {size}", f, 9)
    inner = f[:, 7:56, 7:56]                                             # without the prompt's border: 7 x 7 cells
    pad = np.zeros((len(inner), 49, 63, 4), np.uint8); pad[:, :, :49] = inner
s = torch.load(ROOT / "artifacts/craftax_support_v2/shard-000400.pt", weights_only=False, mmap=True)["episodes"]
f = np.concatenate([e["observations"][np.sort(rng.integers(0, len(e["observations"]), 40))].numpy() for e in s]); stats("Craftax, the map", f, 7)
