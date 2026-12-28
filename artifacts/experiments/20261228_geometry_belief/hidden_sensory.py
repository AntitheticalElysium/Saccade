"""Fix each sensory report before testing how later evidence changes its interpretation.
Classifier sees every stored coarse observation and light. It gets no DEV identity labels.
"""

import numpy as np
import torch
import time, sys
from torch import nn
import stored, decode
from native import OUT, PICK

ROOT = OUT / "objects"


@torch.no_grad()
def run():
    ROOT.mkdir(exist_ok=True)
    tic = time.monotonic()
    ref = np.load(OUT / "read2-stored.npz")
    for g in [2, 3, 4, 5]:
        code, light, y = stored.cells(g)
        for order, seed in enumerate(decode.SEEDS):
            file = ROOT / f"{g}-{seed}.npz"
            if file.exists():
                continue
            m = nn.Sequential(
                nn.Linear(code.size(-1) + light.size(-1), 64),
                nn.LayerNorm(64),
                nn.GELU(),
                nn.Linear(64, 64),
                nn.GELU(),
                nn.Linear(64, 7),
            )
            m.load_state_dict(
                torch.load(OUT / f"object-reader-{seed}.pt", map_location="cpu", weights_only=True)
            )
            m.eval()
            timecell = []
            for lane in range(24):
                v = torch.cat([code[lane], light[lane, :, None, :].expand(-1, 81, -1)], -1)
                sc = m(v).log_softmax(-1)[..., 1:]
                top, cell = sc.max(1)
                _, s = top.cummax(0)
                k = cell[s, torch.arange(6)[None]]
                hit = y[lane, s, k] == torch.arange(1, 7)[None]
                assert np.array_equal(hit[PICK].numpy(), ref["ray"][order, (g - 2) * 24 + lane])
                assert (s <= torch.arange(1001)[:, None]).all()
                timecell.append(torch.stack((s, k, hit.long()), -1).numpy())
            np.savez(file, reports=np.stack(timecell))
            print(g, seed, round(time.monotonic() - tic, 1), flush=True)


if __name__ == "__main__":
    run()
