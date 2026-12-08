"""Count display continuity failures without requiring the dream to follow the recorded path."""
import json

import numpy as np
import torch

from saccade import data as D

from .checkpoint_audit import REPLAY, REF_RUN, RUN
from .play import load_reader
from .temporal import REFIT


def distances(a, b):
    xy = b - a
    xy[..., 0] = (xy[..., 0] + 112) % 224 - 112
    return np.linalg.norm(xy, axis=-1)


def scan(reads):
    phase = np.array([r["phase"] for r in reads])
    life = np.array([r["lives"] for r in reads])
    dots = np.stack([r["pellets"] for r in reads])
    pair = (phase[:-1] == 0) & (phase[1:] == 0) & (life[:-1] == life[1:])
    flips = dots[1:] & ~dots[:-1]
    coord = np.array([[x if x is not None else (np.nan, np.nan) for x in [r["pac"], *r["ghosts"]]] for r in reads])
    distance = distances(coord[:-1], coord[1:])[pair]
    velocity = {"pac": distance[:, 0], "ghost": distance[:, 1:].flatten()}
    return dict(active_pairs=int(pair.sum()), dot_added=int(flips[pair].sum()),
                dot_return_frames=int(np.any(flips[pair], axis=-1).sum()),
                **{k: v[np.isfinite(v)] for k, v in velocity.items()})


def aggregate(rows, bounds=None):
    v = {k: np.concatenate([r[k] for r in rows]) for k in ("pac", "ghost")}
    out = {k: sum(r[k] for r in rows) for k in ("active_pairs", "dot_added", "dot_return_frames")}
    for k, values in v.items():
        if len(values):
            limit = float(np.percentile(values, 99)) if bounds is None else bounds[k]["p99"]
            out[k] = dict(observed=len(values), median=float(np.median(values)), p99=float(np.percentile(values, 99)),
                          limit=limit, outliers=int((values > limit).sum()))
    return out


def audit(checkpoint, label, root):
    reader = load_reader(root / label / "reader.pt")
    encoder, cfg = REFIT.frozen_encoder(checkpoint)
    eps = D.load_split(cfg)["dev"]
    series = {}
    for mode in ("real", "uniform", "eye20"):
        rows = []
        md = "uniform" if mode == "real" else mode
        directory = root / label
        flags = json.loads((directory / (md + ".json")).read_text())
        for j, start in enumerate(flags["rows"]):
            with np.load(directory / f"{md}-{j}.npz") as tape:
                raw = tape["periphery"]
            if mode == "real":
                at, n = start["prefix"], start["frames"]
                frames = D.frames_of(eps[start["index"]], at, at+n-1)
                raw = torch.cat([encoder.periphery(block)[0] for block in torch.from_numpy(frames).split(32)])
            reads = reader.read(raw)
            rows.append(scan(reads))
        series[mode] = aggregate(rows, None if mode == "real" else series["real"])
    return series


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    latest = REPLAY.STEM / "regraded/ckpt_31.pt"
    results = {"step2500": audit(REPLAY.CPS["step2500"], "step2500", REF_RUN),
               "step3000": audit(latest, "step3000", RUN)}
    (RUN / "step3000/continuity.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
