"""Long exposure while the 1001-frame world boundary slips relative to 256-step chunks."""

import sys
from unittest.mock import patch
import stable
import scaled_live as F
import stages
import end_check as E

if __name__ == "__main__":
    assert sys.argv[1] in ("wide", "short")
    with (
        stable.use(),
        F.use("frozen"),
        patch.object(E, "init", stages.other(4909)),
        patch.object(F.scale.Scalar, "mode", "off"),
    ):
        if sys.argv[1] == "wide":
            E.run("wide_long", 256, 52, 4, "rapid", "full")
        else:
            E.run("wide_short", 64, 40, 8, "rapid", "full")
