"""A duration-free compatibility check using F6's actual coarse token path."""

from pathlib import Path
import numpy as np
import torch
from saccade import chooser as CH, model as M

from . import cache as C

ROOT = Path("/tmp/saccade_temporal_teaching")

OUT = ROOT / "native"


def main():
    torch.set_num_threads(3)
    ck = torch.load(
        "artifacts/experiments/20261113_p1f6/run/ckpt_10.pt",
        map_location="cpu",
        weights_only=False,
        mmap=True,
    )
    model = M.M0(ck["cfg"])
    model.load_state_dict(ck["model"])
    model.eval()
    sets = {}
    rng = np.random.default_rng(11)
    for split in ("train", "dev"):
        with np.load(ROOT / f"{split}.npz") as a:
            data = {k: a[k] for k in ("x", "change", "action", "ep", "off")}
        with np.load(C.S.LABELS / f"s0_{split}_labels.npz") as a:
            eps = C.S.episodes(a)
        ids = (
            np.sort(rng.choice(len(data["ep"]), 240, replace=False))
            if split == "train"
            else np.arange(len(data["ep"]))
        )
        episodes = []
        for j, i in enumerate(ids):
            e = eps[data["ep"][i]]
            lo, hi = data["off"][i : i + 2]
            fr = C.D.RP.episode_fields(e.shard, e.slot)["observations"].numpy()
            with torch.no_grad():
                p, v = CH.coarse(model.perception, torch.from_numpy(fr))
            episodes.append(
                (
                    p.numpy().astype(np.float16),
                    v.numpy(),
                    data["action"][lo:hi],
                    data["change"][lo:hi],
                    int(data["ep"][i]),
                )
            )
            if j % 60 == 0:
                print("encode", split, j, flush=True)
        sets[split] = episodes
    for split, data in sets.items():
        OUT.mkdir(parents=True, exist_ok=True)
        offsets = np.r_[0, np.cumsum([len(row[0]) for row in data])]
        p, v, a, c, e = map(list, zip(*data))
        np.savez(
            OUT / f"{split}.npz",
            p=np.concatenate(p),
            v=np.concatenate(v),
            action=np.concatenate(a),
            change=np.concatenate(c),
            ep=np.array(e),
            off=offsets,
        )


if __name__ == "__main__":
    main()
