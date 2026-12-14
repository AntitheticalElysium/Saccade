"""Do factual changes concentrate where the estimated displacement was surprising?"""

import numpy as np
import torch

from saccade import data as D
from saccade import model as M
from saccade import train as T

from .common import ORIG, OUT
from .motion import get_head
from .screen import plan


@torch.no_grad()
def main():
    torch.set_num_threads(2)
    rows = plan()
    cfg = T.load_cfg()
    ep = {e.key: e for e in D.load_split(cfg)["dev"]}
    frames = torch.cat([torch.from_numpy(D.frames_of(ep[r["ep"]], r["t"] - 1, r["t"] - 1)) for r in rows])
    action = torch.tensor([r["action"] for r in rows])
    step = torch.tensor([r["step"] for r in rows])
    out = {}
    for seed in (73034, 94673):
        for w in ("ridge", "mub_min"):
            weights = torch.load(
                ORIG / f"train_{w}_{seed}_96_16/world.pt", mmap=True, map_location="cpu", weights_only=True
            )
            enc = M.Perception(cfg)
            enc.load_state_dict({k[11:]: v for k, v in weights.items() if k.startswith("perception.")})
            m = get_head()
            m.load_state_dict(torch.load(OUT / f"prior_{w}_{seed}.pt", map_location="cpu", weights_only=True))
            p, v = enc.periphery(frames)
            lp = m(p, v, action)[0]
            index = (step[:, None] == m.protos).all(-1).int().argmax(1)
            probs = lp.exp().gather(1, index[:, None])[:, 0].numpy()
            out[f"{w}_{seed}"] = probs
    np.savez_compressed(OUT / "factual_probabilities.npz", **out)


if __name__ == "__main__":
    main()
