"""Two separately controlled starts on the same observation trajectories."""

import numpy as np
from board29 import load, concise, write


def run():
    out = {}
    for n in (1, 2):
        for mode in ("clean", "good", "poor"):
            a, x, _ = load("historical-period" + str(n), mode)
            b, y, _ = load("silent-period" + str(n), mode)
            assert x == y
            r = {
                k: concise(a[k], b[k])
                for k in (
                    "default:return",
                    "default:ordinary",
                    "full:hit",
                    "full:within256",
                    "full:error256",
                    "full:scale256",
                )
            }
            print(
                n,
                mode,
                "return",
                np.round(100 * np.array(r["default:return"]["relative"]), 2),
                "coverage",
                np.round(100 * np.array(r["full:within256"]["difference"]), 2),
            )
            out[mode + str(n)] = r
    write("small_credit", out)


if __name__ == "__main__":
    run()
