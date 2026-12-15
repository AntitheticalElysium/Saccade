"""Matched 32-step dream trajectories and uncertainty about the AP1 writer."""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .common import CAM, HERE, OUT


def main():
    summaries = json.loads((OUT / "pooled.json").read_text())
    archive = {}
    for name in ("ordinary", "load", "replicate"):
        inputs = []
        for path in sorted(OUT.glob(f"dream_*_{name}_visual_none.npz")):
            with np.load(path) as z:
                keys = ["policy", "h", "step", "episode"]
                keys += [
                    f"{w}_{a}_camera_{head}"
                    for w in ("ridge", "mub_min")
                    for a in ("none", "visual")
                    for head in ("t", "c")
                ]
                inputs.append({k: z[k] for k in keys})
        for data in inputs:
            chosen = data["policy"] == "sample"
            for writer in ("ridge", "mub_min"):
                for endpoint in ("visual", "none"):
                    mm = CAM.DELTA[data[f"{writer}_{endpoint}_camera_t"]] - data["step"]
                    terrain = CAM.DELTA[data[f"{writer}_{endpoint}_camera_c"]] - data["step"]
                    indices = np.where(chosen)[0]
                    # Rows are grouped by four lanes, then time within each driver-draw.
                    seq = indices.reshape(-1, 32, 4).transpose(0, 2, 1).reshape(-1, 32)
                    assert np.array_equal(data["h"][seq], np.broadcast_to(np.arange(1, 33), seq.shape))
                    assert (data["episode"][seq] == data["episode"][seq[:, 0:1]]).all()
                    aligned = [(np.cumsum(v[seq], axis=1) == 0).all(-1) for v in (mm, terrain)]
                    archive.setdefault((writer, endpoint), []).append(aligned[0] & aligned[1])
    fig, axes = plt.subplots(1, 2, figsize=(11.3, 4.2), width_ratios=(1.15, 1), layout="constrained")
    ax, other = axes
    for w, label, color in [("ridge", "Ridge", "#125879"), ("mub_min", "Compact", "#ab512e")]:
        for mode, ls in [("visual", "-"), ("none", "--")]:
            y = np.concatenate(archive[w, mode]).mean(0)
            tag = "shared" if mode == "visual" else "native"
            ax.plot(np.arange(1, 33), 100 * y, color=color, lw=2, ls=ls, label=label + ", " + tag)
    ax.set_xlabel("Dream step")
    ax.set_ylabel("Both readers agree with memory position (%)")
    ax.set_xlim(1, 32)
    ax.set_xticks([1, 8, 16, 24, 32])
    ax.set_ylim(0, 104)
    ax.set_title("Does the scene follow the sampled path?", fontsize=12, fontweight="bold", loc="left", pad=10)
    ax.legend(ncols=2, frameon=False, loc="lower left", fontsize=8)
    ax.grid(axis="y", alpha=0.18)
    names = ["Ordinary DEV", "Higher-load DEV", "Highest-load monitor", "Fixed weights, monitor"]
    points = []
    for k in ("own/ordinary", "own/load", "own/replicate", "fixed/replicate"):
        row = summaries[k + "/sample"]
        points.append([row[arm]["known"] for arm in ("native_writer", "writer")])
    other.axvline(0, color="#889197", lw=1.2)
    for i, (label, tag, shift) in enumerate((("Native", "#707d82", -0.1), ("Shared motion", "#007a70", 0.12))):
        mid = np.array([row[i]["delta"] for row in points])
        gap = np.array([row[i]["ci"] for row in points]).T
        other.errorbar(
            mid, np.arange(4) + shift, xerr=np.abs(gap - mid), fmt="o", capsize=3, ms=5, color=tag, label=label
        )
    other.set_yticks(np.arange(4), names)
    other.set_ylim(3.85, -0.55)
    other.legend(ncols=2, frameon=False, loc="lower center", fontsize=8)
    other.set_xlabel("Compact minus ridge (percentage points)")
    other.set_title("Which writer recalls more old terrain?", fontsize=12, fontweight="bold", loc="left", pad=10)
    other.grid(axis="x", alpha=0.12)
    for a in axes:
        a.spines[["top", "right"]].set_visible(False)
    fig.savefig(HERE / "matched_dreams.png", dpi=165, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
