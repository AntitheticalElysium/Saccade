"""Match the historical v2 release and reversal check with v4's native record law."""
import importlib
import json
from pathlib import Path

import numpy as np
import torch

from saccade import data as D, train as T
from artifacts.pacman_display.readers import StateReader
from artifacts.pacman_display.world import load_world

HERE = Path(__file__).resolve().parent
H = importlib.import_module("artifacts.experiments.20261206_steering_decision.held_motion")
P4 = importlib.import_module("artifacts.experiments.20261206_ap1_pacman_v4.panel_v4")


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    groups = {}
    for row in json.loads((H.ROOT / "held_panel.json").read_text()):
        groups.setdefault(row["key"], row)
    rows = list(groups.values())
    ledger = {(q["key"], q["frame"]): q["values"]
              for q in map(json.loads, (H.ROOT / "captured_engine.jsonl").read_text().splitlines())}
    option = [max(r["options"], key=lambda x: x[1])[0] for r in rows]
    anchors = np.array([ledger[r["key"], r["frame"]][p]["anchor"][:2] for r, p in zip(rows, option)])
    true = {}
    for name in ("reversal", "release"):
        xy = np.array([ledger[r["key"], r["frame"]][p if name == "reversal" else "0"]["states"][0][:2]
                       for r, p in zip(rows, option)])
        true[name] = H.S.delta(xy, anchors)
    with np.load(H.POS) as file:
        offsets = dict(zip(file["keys"], np.r_[0, np.cumsum(file["lengths"])]))
        previous = file["pos"][[offsets[r["key"]] + r["frame"] - 2 for r in rows]]
    motion = H.S.delta(anchors, previous)
    eligible = ((H.S.norm(motion) > 1.5) & (H.S.norm(true["reversal"]) > 1.5)
                & (H.S.aim(motion, true["reversal"]) < -.7))
    eps = D.load_split({"data": {"corpus": "artifacts/pacman_v2", "monitor_fraction": .05}})["final"]
    assert all(eps[r["index"]].key == r["key"] for r in rows)
    chk4 = P4.HERE / "run/world/ckpt_10.pt"
    player4 = StateReader(P4.HERE / "run/judge/reader_ckpt_10.pt")
    assert player4.world_sha256 == T.file_sha256(chk4)
    player2 = H.PAIR.DIAG.Tracker().eval()
    player2.load_state_dict(torch.load(H.V2 / "diagnose/readers.pt", weights_only=True, map_location="cpu")["tracker"])
    reads = {}
    for name, loader, ckpt, warm, player in (
            ("v4", P4.S.load, chk4, P4.warm_short, player4.player),
            ("v2", load_world, H.V2 / "world/ckpt_10.pt", H.SHORT.warm_short, player2)):
        world, cfg = loader(ckpt, torch.device("cpu"))
        predicted = {k: [] for k in true}
        for i in range(0, len(rows), 8):
            group = rows[i:i + 8]
            conditions = [warm(world, cfg, eps, r["index"], r["frame"], 48) for r in group]
            for arm in predicted:
                keys = list(map(int, option[i:i + len(group)])) if arm == "reversal" else [0] * len(group)
                predicted[arm].append(np.stack([player.read(H.FIRST.coarse(world, cfg, conditions, keys, seed + i, False))[0].numpy()
                                                for seed in (22764, 22771)]))
        reads[name] = {}
        for arm, items in predicted.items():
            movement = H.S.delta(np.concatenate(items, axis=1), anchors)
            measured = eligible & (H.S.norm(true[arm]) > 1.5)
            correct = (np.isfinite(movement).all(-1) & (H.S.aim(movement, true[arm]) >= .85)
                       & (H.S.norm(movement) >= 1.5))
            reads[name][arm] = correct[:, measured]
        print(name, {k: v.sum(1).tolist() for k, v in reads[name].items()}, flush=True)
        del world
    comparison = {}
    for arm in true:
        a, b = reads["v2"][arm], reads["v4"][arm]
        difference = (b.astype(float) - a).mean(0)
        indexes = np.random.default_rng(4327).integers(0, len(difference), size=(12000, len(difference)))
        comparison[arm] = dict(roots=len(difference), v2=a.sum(1).tolist(), v4=b.sum(1).tolist(),
                               v4_minus_v2=float(difference.mean()),
                               interval=np.quantile(difference[indexes].mean(1), [.025, .975]).tolist())
    (HERE / "held.json").write_text(json.dumps(comparison, indent=2) + "\n")


if __name__ == "__main__":
    main()
