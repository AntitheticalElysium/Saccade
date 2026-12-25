"""What a checkpoint's memory holds of the probe mazes, for the object test (PLAN.md): every stored patch's percept code, its key and its four
values, and the belief before each frame. GPU; uses the maze arm's own passes.

    PYTHONPATH=<the maze arm> python -P codes.py CHECKPOINT NAME      # -> OUT/codes-NAME/G-J.npz
"""
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "20261222_maze_3d")]
import answers as A
from saccade import data as D, model as M, train as TR

OUT = Path.home() / ".cache/saccade_runs/20261223_maze_object_test"


@torch.no_grad()
def main():
    ck = torch.load(sys.argv[1], weights_only=False, map_location="cpu", mmap=True)
    cfg, model = ck["cfg"], M.M0(ck["cfg"])
    model.load_state_dict(ck["model"])
    model.to(A.DEV).eval()
    to = OUT / f"codes-{sys.argv[2]}"
    to.mkdir(parents=True, exist_ok=True)
    eps = D.load_split(cfg)["probe"]
    for i in range(0, len(eps), 2):
        name = [D.episode_fields(e)["episode_id"].split(":")[1:] for e in eps[i:i + 2]]
        with TR.autocast(A.DEV, cfg):
            c, Pe, emb, record = A.encode(model, eps[i:i + 2])
            y, _ = model.belief(model.belief.tokens(emb, c["reward"], c["terminated"], c["action"], c["felt"]), model.belief.initial(2, A.DEV))
            bp = torch.cat([torch.zeros_like(y[:, :1]), y[:, 1::2][:, :-1]], 1)
            st = A.write(model, cfg, c, Pe, record, bp, torch.Generator(A.DEV).manual_seed(i))
        half = lambda x: x.to(torch.float16).cpu().numpy()
        for m, (g, j) in enumerate(name):
            np.savez(to / f"{g}-{j}.npz", percept=half(Pe.p[m]), key=half(st.key[m, A.P:st.t]), value=half(st.value[:, m, A.P:st.t].permute(1, 2, 0, 3)), belief=half(bp[m]))
        if i % 48 == 0:
            print(i, len(eps), flush=True)


if __name__ == "__main__":
    main()
