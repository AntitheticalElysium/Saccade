"""Strict sensor boundary. The fitting path only opens files for its declared inputs."""

import argparse
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F

HOME = Path(__file__).resolve().parent
ROOT = HOME.parents[2]
OUT = HOME / "run"
OUT.mkdir(exist_ok=True)
SPLIT = {"fit": range(10, 14), "monitor": [0], "dev": range(2, 6)}


def retina(frame):
    """Exactly 3x3 quantized samples in each 7x7 cell, no access to its range channel."""
    assert frame.shape[-3:-1] == (63, 63)
    x = frame[..., :3].reshape(-1, 9, 7, 9, 7, 3).permute(0, 1, 3, 5, 2, 4).reshape(-1, 3, 7, 7)
    u = F.adaptive_avg_pool2d(x.float(), 3).round()
    return u.reshape(-1, 9, 9, 3, 3, 3).permute(0, 3, 1, 4, 2, 5).reshape(*frame.shape[:-3], 3, 27, 27)


def gather(split):
    assert split in SPLIT
    prefix = "train" if split == "fit" else split
    for group in SPLIT[split]:
        f = ROOT / f"artifacts/maze_v2/shard-{group:06d}.pt"
        where = OUT / f"rgb{group:02d}.pt"
        if where.exists() and (OUT / f"instrument{group:02d}.pt").exists():
            continue
        rows = torch.load(f, weights_only=False, map_location="cpu", mmap=True)["episodes"]
        assert len(rows) == 24 and all(r["split"] == prefix for r in rows)
        images = []
        for r in rows:
            x = r["observations"][..., :3].contiguous()
            cells = x.unfold(1, 7, 7).unfold(2, 7, 7)
            # The adaptive 7 -> 3 bins are [0..2], [2..4], [4..6].
            g = F.avg_pool2d(cells.reshape(-1, 3, 7, 7).float(), 3, 2).round().byte()
            y = g.reshape(-1, 9, 9, 3, 3, 3).permute(0, 3, 1, 4, 2, 5).reshape(-1, 3, 27, 27)
            if not images:
                np.testing.assert_array_equal(y[:3].numpy(), retina(x[:3]).numpy())
                z = r["observations"][:3].clone()
                z[..., 3].bitwise_not_()
                assert torch.equal(retina(z), y[:3].float())
            images.append(y)
        for key, datum in [
            ("rgb", torch.stack(images)),
            ("command", torch.stack([r["actions_taken"].long() for r in rows])),
            ("instrument", torch.stack([r["geometry"][:, -3:].clone() for r in rows])),
        ]:
            name = OUT / f"{key}{group:02d}.pt"
            datum = datum.contiguous()
            assert datum.untyped_storage().nbytes() == datum.numel() * datum.element_size()
            torch.save(datum, name.with_suffix(".partial"))
            name.with_suffix(".partial").replace(name)
        del rows
        print(prefix, group, len(images), flush=True)


def load(which, sense, limit=None):
    ids = SPLIT[which]
    assert sense in ("rgb", "instrument", "command")
    rows = torch.cat(
        [
            torch.load(OUT / f"{sense}{i:02d}.pt", weights_only=True, mmap=True, map_location="cpu")
            for i in ids
        ]
    )
    return rows[:limit]


if __name__ == "__main__":
    x = argparse.ArgumentParser()
    x.add_argument("split", choices=list(SPLIT), nargs="+")
    for tag in x.parse_args().split:
        gather(tag)
