"""Break the correspondence while preserving the set of places, the walk, and both predicted vectors."""

import json
import numpy as np
import decode as P
from readout import norm, summarize
from evidence import interval
from survey import PICK
from pathlib import Path

MODES = [
    "history",
    "path",
    "one",
    "input",
    "recent",
    "lower",
    "belief",
    "pred",
    "without",
    "fresh",
    "denied",
    "narrow",
    "sketch",
    "phase",
    "both",
    "stored",
]


def run():
    d, _, _ = P.targets([2, 3, 4, 5])
    mask = (d["when"] >= 65) & (d["when"] < 1500) & d["known"] & (np.arange(6) != d["goal"][..., None])
    i, j = np.triu_indices(6, 1)
    bodies = d["direction"]
    a, b = bodies[:, :, i], bodies[:, :, j]
    keep = mask[:, :, i] & mask[:, :, j] & ((a * b).sum(-1) < 0.5)
    sub = keep & (np.minimum(d["when"][:, :, i], d["when"][:, :, j]) > 256)
    out = {}
    maes = {}
    for tag in MODES:
        scores = np.load(P.OUT / f"read2-{tag}.npz")["pred"][..., 48:66]
        u = norm(scores.reshape(*scores.shape[:-1], 6, 3)[..., :2])
        p, r = u[:, :, :, i], u[:, :, :, j]
        distance = lambda a, b: np.rad2deg(np.arccos(np.clip((a * b).sum(-1), -1, 1)))
        yes = 0.5 * (distance(p, a) + distance(r, b))
        no = 0.5 * (distance(p, b) + distance(r, a))
        z = (no - yes).mean(0)
        out[tag] = {}
        for name, sel in [("old", keep), ("past256", sub)]:
            m = np.arange(len(sel))
            out[tag][name] = dict(
                items=int(sel.sum()),
                own=interval(yes.mean(0), m, sel),
                wrong=interval(no.mean(0), m, sel),
                gain=interval(z, m, sel),
            )
        maes[tag] = z
    report = dict(
        models=out,
        vs_sketch={k: interval(u - maes["sketch"], np.arange(len(keep)), keep) for k, u in maes.items()},
    )
    report["ray_sensitivity"] = []
    for vis in np.load(P.OUT / "read2-stored.npz")["ray"]:
        report["ray_sensitivity"].append(interval(vis, np.arange(len(mask)), mask))
    report["denial_max_relative_error_vs_replay"] = float(
        max(np.load(P.OUT / "prior" / f"{g}-{j}.npz")["error"].item() for g in P.GROUPS for j in range(24))
    )
    (Path(__file__).parent / "identity.json").write_text(json.dumps(report, indent=1) + "\n")
    summary = summarize(
        2, ["phase", "sketch", "both", "stored", "ceiling", "path", "fresh", "denied", "narrow"]
    )
    for k, q in summary["results"].items():
        if k.startswith(("wall", "distance", "angle")):
            for mode in ("ceiling", "stored"):
                del q[mode]
        elif k.startswith("unseen"):
            del q["ceiling"]
    for k in ("ceiling", "stored"):
        del summary["AUC"][k]
    summary["only_object_controls"] = ["stored", "ceiling"]
    summary["trajectory_is_motion_control"] = True
    (Path(__file__).parent / "native2_plus.json").write_text(
        json.dumps(summary, indent=1, default=float, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    run()
