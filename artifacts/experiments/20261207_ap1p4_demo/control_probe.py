"""Matched frozen turn, straight, reversal and release tests for action guidance."""
from contextlib import nullcontext
import argparse
import json
from time import perf_counter

import numpy as np
import torch

from saccade import data as D

from .action_guidance import PlayerSupport, guidance
from .final_checkpoint import ARM, HELD, P4, Tracker, V2, uncertainty
from .sampling_stability import AUDIT, FULL_READER, OUT, STOP
from .play import load_reader


STEPS = {"native": (1., None), "early": (1.5, 2), "full": (1.5, None), "strong": (2., None)}


def outcome(model, cfg, first, snap, commands, seed, mode, support):
    scale, count = STEPS["strong" if mode == "focused" else mode]
    ctx = guidance(model.denoiser, scale, count, support if mode == "focused" else None) if scale != 1 else nullcontext()
    with ctx:
        return first.coarse(model, cfg, snap, commands, seed, False)


def paired(result, mask=None):
    if mask is not None:
        result = {k: v[:, mask] for k, v in result.items()}
    return {k: {"correct": int(v.sum()), "n": v.size,
                "delta": uncertainty((v.astype(float) - result["native"]).mean(0))}
            for k, v in result.items()}


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--focused", action="store_true")
    args = p.parse_args()
    modes = ("native", "focused") if args.focused else tuple(STEPS)
    torch.set_num_threads(3)
    model, cfg = AUDIT.V4.load(STOP, torch.device("cpu"))
    reader = load_reader(FULL_READER)
    tracker = Tracker(reader)
    support = PlayerSupport(reader, torch.device("cpu")) if args.focused else None
    panel = json.loads((ARM.HERE / "run/sealed_v4_dev.json").read_text())
    eps = D.load_split(cfg)["dev"]
    xy = {m: {k: [] for k in ARM.ARMS} for m in modes}
    start = perf_counter()
    for j in range(0, len(panel["trials"]), 8):
        rows = panel["trials"][j:j+8]
        snap = [P4.warm_short(model, cfg, eps, r["source_index"], r["frame"], 48) for r in rows]
        for k in ARM.ARMS:
            commands = [r["branches"][k]["keys"][0] for r in rows]
            for mode, arms in xy.items():
                arms[k].append(np.stack([tracker.read(outcome(model, cfg, ARM.FIRST, snap, commands, j+seed, mode, support))[0].numpy()
                                         for seed in (26641, 26643)]))
        print("junctions", j+len(rows), round(perf_counter()-start, 1), flush=True)
    turn, straight, both = {}, {}, {}
    for mode, arms in xy.items():
        values = {k: np.concatenate(v, axis=1) for k, v in arms.items()}
        res = [P4.SHORT.directions(panel, {k:v[d] for k,v in values.items()}) for d in (0, 1)]
        turn[mode] = np.stack([r["turn"] for r in res])
        straight[mode] = np.stack([r["straight"] for r in res])
        both[mode] = turn[mode] & straight[mode]
    report = {"junctions": {k: paired(v) for k, v in (("turn", turn), ("straight", straight), ("both", both))}}
    report["by_command"] = {k: {str(d): paired(v, np.array([r["branches"][k]["keys"][0] == d for r in panel["trials"]]))
                                for d in range(1, 5) if any(r["branches"][k]["keys"][0] == d for r in panel["trials"])}
                             for k, v in (("turn", turn), ("straight", straight))}
    dest = OUT / ("control-focused.json" if args.focused else "control-v2.json")
    dest.write_text(json.dumps(report, indent=2) + "\n")
    print(report["junctions"], flush=True)

    h = HELD
    grouped = {}
    for a in json.loads((h.ROOT / "held_panel.json").read_text()):
        grouped.setdefault(a["key"], a)
    rows = list(grouped.values())
    ledger = {(a["key"], a["frame"]): a["values"] for a in
              map(json.loads, (h.ROOT / "captured_engine.jsonl").read_text().splitlines())}
    command = [max(a["options"], key=lambda x: x[1])[0] for a in rows]
    states = [ledger[r["key"], r["frame"]] for r in rows]
    orig = np.array([v[c]["anchor"][:2] for v, c in zip(states, command, strict=True)])
    goal = {k: h.S.delta(np.array([v[c if k == "reversal" else "0"]["states"][0][:2]
                                  for v, c in zip(states, command, strict=True)]), orig)
            for k in ("reversal", "release")}
    with np.load(h.POS) as f:
        offsets = dict(zip(f["keys"], np.r_[0, np.cumsum(f["lengths"])]))
        prior = f["pos"][[offsets[r["key"]] + r["frame"] - 2 for r in rows]]
    motion = h.S.delta(orig, prior)
    use = (h.S.norm(motion) > 1.5) & (h.S.norm(goal["reversal"]) > 1.5) & (h.S.aim(motion, goal["reversal"]) < -.7)
    rows = list(np.asarray(rows, dtype=object)[use])
    command, orig = np.asarray(command, dtype=int)[use], orig[use]
    goal = {k: v[use] for k, v in goal.items()}
    eps = D.load_split(V2)["final"]
    samples = {k: {m: [] for m in modes} for k in goal}
    for j in range(0, len(rows), 8):
        batch = rows[j:j+8]
        assert all(eps[r["index"]].key == r["key"] for r in batch)
        snap = [P4.warm_short(model, cfg, eps, r["index"], r["frame"], 48) for r in batch]
        for k, modes in samples.items():
            commands = command[j:j+len(batch)].tolist() if k == "reversal" else [0]*len(batch)
            for mode, positions in modes.items():
                positions.append(np.stack([tracker.read(outcome(model, cfg, h.FIRST, snap, commands, j+seed, mode, support))[0].numpy()
                                           for seed in (22764, 22771)]))
    report["held"] = {}
    for k, modes in samples.items():
        a = {}
        for mode, positions in modes.items():
            v = h.S.delta(np.concatenate(positions, axis=1), orig)
            a[mode] = np.isfinite(v).all(-1) & (h.S.norm(v) >= 1.5) & (h.S.aim(v, goal[k]) >= .85)
        report["held"][k] = paired(a, h.S.norm(goal[k]) > 1.5)
    dest.write_text(json.dumps(report, indent=2) + "\n")
    print(report["held"], flush=True)


if __name__ == "__main__":
    main()
