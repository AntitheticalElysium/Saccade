"""Observe cached feed-forward repeats while timing the complete learner."""

import sys
from pathlib import Path
import json
from unittest.mock import patch
import scaled_live as live


def check(label, t, n, w):
    stats = {"fresh": 0, "repeated": 0}
    op = live.E.keep.Down
    original = op.forward

    def meter(ctx, x, m, slot):
        key = "fresh" if not slot else "repeated"
        stats[key] += 1
        return original(ctx, x, m, slot)

    with live.use("frozen"), patch.object(op, "forward", staticmethod(meter)):
        live.E.run(label, t, n, w, "retained", "full")
    print(stats)
    Path(__file__).with_name(label + "_counts.json").write_text(json.dumps(stats, indent=1) + "\n")


if __name__ == "__main__":
    check(*sys.argv[1:])
