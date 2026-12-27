"""Single, guarded invocation of an isolated spatial-belief test."""

from pathlib import Path
import runpy
import sys
import quiet

if __name__ == "__main__":
    quiet.start()
    where = Path(__file__).resolve().parent.parent / "20261228_camera_world"
    sys.path.insert(0, str(where))
    allowed = {
        "felt",
        "instrument",
        "lagged",
        "near",
        "scale",
        "scaled_live",
        "scale_monitor",
        "agreement",
        "event",
        "diagnose_run",
        "derivatives",
        "online",
        "after",
        "phase_price",
        "margin",
        "economy",
        "lockstep",
        "private",
        "refine",
        "during",
        "neutral_step",
        "one_view",
        "crossed",
        "rounds",
        "support",
        "retune",
        "retention",
        "latency",
        "cross",
        "continuity",
        "whole_trace",
        "stages",
        "expected",
        "release",
        "monitor",
        "adaptive",
        "recover",
        "pilot",
        "judge",
        "instant",
        "active",
        "exercise_time",
        "price",
        "budget",
        "speed_test",
        "stream_check",
        "end_check",
    }
    k = sys.argv.pop(1)
    assert k in allowed
    runpy.run_path(str(where / (k + ".py")), run_name="__main__")
