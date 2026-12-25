"""Rebuild large temporary activation tables without retraining any of the fitted readers."""

import inside as I
import outcomes as O
from net import setup, guard
from pathlib import Path


def main():
    setup()
    world = I.model("control", I.DEV)
    orig = O.D
    for d, gs in [
        (orig, range(28, 41)),
        (Path.home() / ".cache/saccade_runs/20261218_request_context/data", range(9, 13)),
    ]:
        O.D = I.D = d
        for g in gs:
            guard()
            if not (I.cache / f"state_{g}.npy").exists():
                O.score(world, g, False)
            I.extract(world, g)
    O.D = I.D = orig
    import visual

    visual.beliefs()


if __name__ == "__main__":
    main()
