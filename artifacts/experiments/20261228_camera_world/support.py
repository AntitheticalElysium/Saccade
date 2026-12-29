"""A still body is weak evidence about an error proportional to distance.
The trial uses no command, threshold, episode id, score, or sensor tag deciding when to apply it.
"""

import sys
from contextlib import contextmanager, nullcontext
from unittest.mock import patch
import event
import scale
import lagged
import refine
import instrument
from cross import J, extra


@contextmanager
def use():
    with patch.object(lagged, "Delayed", scale.Scalar), patch.object(scale.Scalar, "mode", "cue"):
        with event.sensitive()():
            yield


def run(kind):
    extended = kind.endswith("72")
    lens = kind.replace("72", "")
    name = "protected" + kind
    with use(), extra() if extended else nullcontext(), instrument.rename("pilot", name):
        if lens == "only":
            J.run("pilot", ["clean", "intact"])
        elif lens == "joint":
            with refine.optical():
                J.run("pilot", ["clean", "intact"])
        elif lens == "slope":
            import one_view

            with one_view.use():
                J.run("pilot", ["clean", "intact"])
        else:
            raise ValueError("Unknown arm")


if __name__ == "__main__":
    if sys.argv[1] == "check":
        import stream_check

        with use():
            stream_check.run("support_check")
    else:
        run(sys.argv[1])
