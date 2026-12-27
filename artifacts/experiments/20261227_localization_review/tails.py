"""Report the severe errors of the prediction oracle. Reproject actual past geometry on CPU.
This counts candidates. It cannot say how strongly they were attended to.
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch

from prior import B, H

sys.path.insert(0, str(H.parent / "20261225_grown_together" / "arm/maze"))
from saccade import space as sp


def support(g, t, residual):
    # The alignment intervention transforms every old filing outside
    # the block and its eight prefix frames. All 81 cells are stored.
    eye = sp.eye(g)[t]
    old = sp.point(g)[: t - 8, :, :3].reshape(-1, 3)
    now = sp.view(g)[t + 32 : t + 64]
    rad = np.deg2rad(residual[2] * 20.0)
    a, b = np.cos(rad), np.sin(rad)
    r = torch.tensor([[a, -b, 0.0], [b, a, 0.0], [0.0, 0.0, 1.0]], dtype=torch.float32)
    x = (old - eye) @ r.T + eye + torch.tensor([*residual[:2], 0.0], dtype=torch.float32)
    counts = []
    for v in now.split(4):
        u, w = sp.project(v[:, None], x[None])
        keep = (w > sp.NEAR) & ((u >= 0) & (u < 9)).all(-1)
        step, which = torch.where(keep)
        ij = u[step, which].floor().long()
        freq = torch.bincount(step * 81 + ij[:, 1] * 9 + ij[:, 0], minlength=len(v) * 81)
        counts.append(freq)
    rv = torch.cat(counts).float()
    assert rv.numel() == 32 * 81
    return dict(mean_count=rv.mean().item(), fraction=(rv > 0).float().mean().item())


def main():
    maps = np.load(Path.home() / ".cache/saccade_runs/20261223_maze_judge/panel/dev.npz")["mazes"]
    rows = []
    traces = []
    for i in sorted(B):
        with np.load(H / "run" / f"comp-{i:02d}.npz") as h:
            geom = None
            for j, kind in enumerate(h["kind"]):
                if not kind:
                    continue
                cost = h["loss"][j, :, 32:].astype(float).mean(-1)
                options = np.array([0, 4, 8])
                choice = options[cost[options].argmin()]
                pos = h["travel"][j]
                best = options[pos[options].argmin()]
                flagged = pos[choice] - pos[0] > 0.25
                t = int(h["when"][j])
                info = dict(
                    maze=i,
                    start=t,
                    kind=int(kind),
                    offered=int(choice),
                    ideal=int(best),
                    stays_m=float(pos[0]),
                    chosen_m=float(pos[choice]),
                    ideal_m=float(pos[best]),
                    stays_loss=cost[0],
                    chosen_loss=cost[choice],
                    empty_loss=cost[9],
                    true_loss=cost[10],
                    turn_deg=abs(float(h["error"][j, choice, 2])) * 20,
                    worse=bool(flagged),
                )
                rows.append(info)
                if not flagged:
                    continue
                if geom is None:
                    batch, slot = maps[i]
                    geom = torch.load(
                        H.parents[1] / f"maze_v2/shard-{batch:06d}.pt",
                        mmap=True,
                        map_location="cpu",
                        weights_only=False,
                    )["episodes"][slot]["geometry"].float()
                traces.append(
                    dict(
                        **info,
                        stay=support(geom, t, h["error"][j, 0]),
                        chosen=support(geom, t, h["error"][j, choice]),
                        exact=support(geom, t, np.zeros(3)),
                    )
                )

    def group(values):
        def field(k):
            return np.array([q[k] for q in values])

        return dict(
            n=len(values),
            maps=len(set(q["maze"] for q in values)),
            bypass=int(sum(field("empty_loss") < field("chosen_loss"))),
            greater_25cm=int(sum(field("chosen_m") > field("ideal_m") + 0.25)),
            median=float(np.median(field("chosen_m"))),
            uncorrected_median=float(np.median(field("stays_m"))),
            worst=max(field("chosen_m")),
            mean=field("chosen_m").mean(),
            uncorrected=field("stays_m").mean(),
        )

    summary = dict(
        all=group(rows),
        severe=group(traces),
        without_worst_maze=group(
            [r for r in rows if r["maze"] != max(traces, key=lambda q: q["chosen_m"])["maze"]]
        ),
    )
    for k in ["mean_count", "fraction"]:

        def ratio(q):
            return q["chosen"][k] / max(1.0e-12, q["stay"][k])

        summary[k] = dict(
            median_ratio=float(np.median(list(map(ratio, traces)))),
            fell=sum(ratio(q) < 1 for q in traces),
            below_half=sum(ratio(q) < 0.5 for q in traces),
        )
    assert len(rows) == 216 and summary["all"]["greater_25cm"] == 42
    data = dict(summary=summary, severe=sorted(traces, key=lambda r: -r["chosen_m"]))
    print(summary, data["severe"][0])
    (H / "tails.json").write_text(json.dumps(data, allow_nan=False, indent=1) + "\n")


if __name__ == "__main__":
    main()
