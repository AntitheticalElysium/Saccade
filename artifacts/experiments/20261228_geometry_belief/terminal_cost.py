"""One full TRAIN recording, no actor, for timing only. Do not select on forecast scores."""

import time, sys, json, torch
from terminal import W, N, A, HOME, S, build, sensors, Queries, play_book
import numpy as np


@torch.no_grad()
def measure():
    parts, source = build(9)
    data = sensors(10, 0, "poor", 1001)
    tic = time.monotonic()
    method = Queries(data, A.model(), 10, 0)
    prepared = time.monotonic() - tic
    with S.active():
        out = play_book(
            data[1], parts, np.array([127, 256, 376, 520, 640, 760, 900, 1000]), 419 + 10 * 24, method
        )
    assert out["errors"].shape == (8, 5, 81) and np.isfinite(out["errors"]).all()
    row = dict(
        steps=len(out["fix"]),
        served=source["eye"],
        version=source["special"],
        seconds=time.monotonic() - tic,
        preparation=prepared,
        resident=W.resident(),
        new=float(out["variation"].mean()),
    )
    (HOME / "terminal_cost.json").write_text(json.dumps(row, indent=1) + "\n")
    print(row, flush=True)


if __name__ == "__main__":
    measure()
