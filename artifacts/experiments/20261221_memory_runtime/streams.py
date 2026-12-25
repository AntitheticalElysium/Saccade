"""Archive actual original TRAIN episodes for budget sampling, using the data module's own tape."""

from pathlib import Path
import time, numpy as np, json, yaml
from saccade import data as D

root = Path(__file__).resolve().parent


def run():
    cfg = yaml.safe_load(Path("saccade/m0.yaml").read_text())
    start = time.monotonic()
    eps = D.load_split(cfg)["train"]
    print(len(eps), "loaded", round(time.monotonic() - start, 2))
    out = {}
    for seed in (48404, 41849, 781206, 98312):
        s = D.Streams(eps, 16, 8, seed, sensor=cfg["memory"]["sensor"])
        weights = []
        tic = time.monotonic()
        c = s.next(2560)
        dt = time.monotonic() - tic
        row = {k: v[:, 8:] for k, v in c.items() if k != "target"}
        values = row.pop("frames")
        np.save(root / f"run/orig_{seed}.npy", values)
        np.savez(root / f"run/orig_{seed}.npz", **row)
        out[seed] = dict(seconds=dt, worlds=int(row["first"].sum()), n=len(eps))
        print(seed, out[seed], flush=True)
    (root / "streams.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    run()
