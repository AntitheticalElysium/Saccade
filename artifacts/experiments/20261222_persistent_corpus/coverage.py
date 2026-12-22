"""Rare events and transitions in the training data (the user, 12-22): how often each occurs in the single-life corpus and in
the persistent one, how many distinct examples each run holds, and how often a 25.6 M frame run meets it: AP1 world 1 (single
lives only) against AP1.5 (half and half). Simulator labels, data only. The single lives are the 7,672 trained on: the 397 held out
for the monitor are left out (Codex, 20261222_launch_review).

    PYTHONPATH=. python artifacts/experiments/20261222_persistent_corpus/coverage.py            # -> coverage.txt
"""
import glob, sys
from pathlib import Path

import numpy as np
from craftax.craftax_classic.constants import Achievement, BlockType
from craftax.craftax_classic.envs.craftax_state import Inventory

ROOT = Path(__file__).resolve().parents[3]
INV = list(Inventory.__dataclass_fields__)
FRAMES = 25.6e6


def events(L):
    """{event: bool per transition} from the labels before (s) and after (n) each action."""
    end = np.cumsum(L["ep_T"] + 1) - 1
    keep = np.ones(len(L["s_pos"]), bool); keep[end] = False
    s, n = np.nonzero(keep)[0], np.nonzero(keep)[0] + 1
    a, body, inv, sleep = L["t_action"], L["s_body"].astype(int), L["s_inv"].astype(int), L["s_sleep"]
    d, di = body[n] - body[s], inv[n] - inv[s]
    centre = L["s_view"][n][:, 3, 4]
    out = {f"first {x.name.lower().replace('_', ' ')}": L["s_ach"][n][:, x.value] & ~L["s_ach"][s][:, x.value] for x in Achievement}
    out.update({f"+1 {k}": di[:, INV.index(k)] > 0 for k in ("wood", "stone", "coal", "iron", "diamond", "sapling")})
    out["food up"], out["drink up"], out["energy up"], out["health up"] = (d[:, k] > 0 for k in (1, 2, 3, 0))
    out["food down"], out["drink down"], out["energy down"] = (d[:, k] < 0 for k in (1, 2, 3))
    for k in (1, 2, 3, 4, 5, 7):
        out[f"health -{k}"] = d[:, 0] == -k
    out["health -8 or worse"] = d[:, 0] <= -8
    out["falls asleep"], out["wakes"] = ~sleep[s] & sleep[n], sleep[s] & ~sleep[n]
    out["hurt while asleep"] = sleep[s] & (d[:, 0] < 0)
    out["dies"] = L["t_terminated"].astype(bool)
    out["dies in lava"] = out["dies"] & (centre == BlockType.LAVA.value)
    out["dies asleep"] = out["dies"] & sleep[s]
    out["dies otherwise"] = out["dies"] & ~out["dies in lava"] & ~sleep[s]
    seen = lambda k: L[f"s_{k}_m"][s] & (np.abs(L[f"s_{k}_p"][s] - L["s_pos"][s][:, None]) <= (3, 4)).all(-1)
    for k in ("zombies", "skeletons", "arrows", "cows"):
        out[f"frame with {k}"] = seen(k).any(-1)
    view = L["s_view"][s]
    for b in ("DIAMOND", "IRON", "LAVA", "RIPE_PLANT", "FURNACE"):
        out[f"frame with {b.lower().replace('_', ' ')}"] = (view == BlockType[b].value).any((1, 2))
    out["frame in the dark (light < 0.5)"] = L["s_light"][s] < 0.5
    out["placement that worked"] = np.isin(a, (7, 8, 9, 10)) & (di.min(1) < 0)
    out["craft that worked"] = np.isin(a, range(11, 17)) & (di.max(1) > 0)
    return out


def total(files, train=None):
    """train: keep these episodes (the label file's order) alone."""
    acc, n = {}, 0
    for f in files:
        with np.load(f) as z:
            L = {k: z[k] for k in z.files}
        e, keep = events(L), np.ones(len(L["t_action"]), bool) if train is None else np.repeat(train(L), L["ep_T"])
        e = {k: v & keep for k, v in e.items()}
        n += int(keep.sum())
        for k, v in e.items():
            acc[k] = acc.get(k, 0) + int(v.sum())
    return acc, n


def main():
    from saccade import data as D, train as TR
    ids = {(e.shard, e.slot) for e in D.load_split(TR.load_cfg())["train"] if not e.world}
    old, n_old = total([ROOT / "artifacts/eda/s0/s0_train_labels.npz"], lambda L: np.array([(a, b) in ids for a, b in zip(L["ep_shard"], L["ep_slot"])]))
    files = [f for f in sorted(glob.glob(str(ROOT / "artifacts/craftax_persistent_v1/labels/batch-*.npz"))) if int(f[-10:-4]) < 86]
    new, n_new = total(files)
    size = 86 * 24 * 2520
    lines = [f"single lives {n_old / 1e6:.2f} M transitions | persistent {n_new / 1e6:.2f} M read ({len(files)} of 86 training batches), scaled to {size / 1e6:.2f} M",
             f"passes in {FRAMES / 1e6:.1f} M frames: world 1 {FRAMES / n_old:.1f} over single lives | AP1.5 {FRAMES / 2 / n_old:.1f} over single lives, {FRAMES / 2 / size:.1f} over persistent worlds", "",
             f"{'event':36s}{'per 1,000 steps':>18s}{'distinct examples':>22s}{'met in the run':>26s}{'':>8s}",
             f"{'':36s}{'single':>9s}{'persist.':>9s}{'world 1':>11s}{'AP1.5':>11s}{'world 1':>13s}{'AP1.5':>13s}{'ratio':>8s}"]
    for k in old:
        a, b = old[k] / n_old, new[k] / n_new
        w1, w15 = FRAMES * a, FRAMES / 2 * (a + b)
        lines.append(f"{k:36s}{1e3 * a:9.3f}{1e3 * b:9.3f}{old[k]:11,d}{int(old[k] + b * size):11,d}{int(w1):13,d}{int(w15):13,d}{w15 / max(w1, 1e-9):8.2f}")
    text = "\n".join(lines) + "\n"
    print(text)
    (Path(__file__).parent / "coverage.txt").write_text(text)


if __name__ == "__main__":
    main()
