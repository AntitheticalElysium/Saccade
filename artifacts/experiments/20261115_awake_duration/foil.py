import argparse
import json
from pathlib import Path
import numpy as np
import torch
import lightgbm as lgb

from . import audit as a


def main(root, variant):
    torch.set_num_threads(2)
    rng = np.random.default_rng(12)
    raw = rng.integers(0, 256, (7, 63, 63, 3), dtype=np.uint8)
    t = 7
    cells = (
        torch.tensor(raw)
        .reshape(t, 9, 7, 9, 7, 3)
        .permute(0, 1, 3, 5, 2, 4)
        .reshape(-1, 3, 7, 7)
        .float()
    )
    ref = (
        torch.nn.functional.adaptive_avg_pool2d(cells, 3)
        .round()
        .byte()
        .reshape(t, 81, 27)
        .numpy()
    )
    assert np.array_equal(a.pool(raw), ref)
    banks = [
        ("food", "artifacts/experiments/20261108_full_frame_change/phase_bank.pt", 64),
        (
            "energy",
            "artifacts/experiments/20261111_p1f5/readings/dissection/energy_bank.pt",
            66,
        ),
    ]
    out = {}
    for tag, path in [("raw", root), ("normalized", variant)]:
        a.NORMALIZED = tag == "normalized"
        net = lgb.Booster(model_file=str(path / "full.txt"))
        out[tag] = {}
        for name, path, slot in banks:
            rows = []
            for row in torch.load(path, weights_only=False, map_location="cpu"):
                q = row["end"]
                d = len(row["prefix_frames"]) + q
                xs = []
                for branch in range(2):
                    f = np.concatenate(
                        [row["prefix_frames"], row["frames"][branch, : q + 2]]
                    )
                    act = np.r_[row["prefix_actions"], np.zeros(q + 2)]
                    x, _, _ = a.bundle(f, act)
                    f[d - 9] = (
                        (f[d - 9].astype(np.int16) + 3).clip(0, 255).astype(np.uint8)
                    )
                    z, _, _ = a.bundle(f, act)
                    assert np.array_equal(x[-1, slot, :-1], z[-1, slot, :-1])
                    xs.extend([x[-1, slot], z[-1, slot]])
                xs = np.stack(xs)
                y = net.predict(xs, num_threads=2)
                rows.append([*xs[:, -1], *y])
            a0 = np.asarray(rows)
            out[tag][name] = {
                "n": len(rows),
                "age_mean_due_clean_foil_delayed_clean_foil": a0[:, :4]
                .mean(0)
                .tolist(),
                "mass_mean_due_clean_foil_delayed_clean_foil": a0[:, 4:]
                .mean(0)
                .tolist(),
                "foil_reset_due": int((a0[:, 0] != a0[:, 1]).sum()),
                "foil_contrast_pos": int((a0[:, 5] > a0[:, 7]).sum()),
            }
    print(json.dumps(out, indent=2))
    (root / "foil.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("raw", type=Path)
    parser.add_argument("normalized", type=Path)
    args = parser.parse_args()
    main(args.raw, args.normalized)
