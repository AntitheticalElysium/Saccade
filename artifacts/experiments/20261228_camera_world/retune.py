"""A stationary calibration panel reused from the original 512 walks for both learners."""

import sys
import time
import json
from pathlib import Path
from unittest.mock import patch
import torch
import scale
import instrument
from expected import R, judge as J

HERE = Path(__file__).parent.resolve()


def active(tag, mode):
    assert tag in ("pilot", "online")
    from contextlib import ExitStack

    pool = ExitStack()
    pool.enter_context(patch.object(scale, "TRAIN", HERE / "run" / ("retune-" + tag + ".npz")))
    pool.enter_context(patch.object(scale, "CAL", HERE / ("retune-" + tag + ".json")))
    pool.enter_context(patch.object(scale, "SOURCE", HERE / "run" / (tag + ".pt")))
    pool.enter_context(scale.use(mode))
    orig = torch.nn.Module.load_state_dict

    def only(m, values, *a, **kw):
        if isinstance(m, R.M.M0):
            extra = set(values) - set(m.state_dict())
            safe = {
                "sensor.history",
                "sensor.seen",
                "sensor.fit_mean",
                "sensor.fit_std",
                "sensor.fit_line",
                "sensor.fit_constant",
            }
            if tag == "online":
                assert extra == safe
            else:
                assert not extra
            values = {k: v for k, v in values.items() if k not in extra}
        return orig(m, values, *a, **kw)

    pool.enter_context(patch.object(R.M.M0, "load_state_dict", only))
    return pool


if __name__ == "__main__":
    task, name = sys.argv[1:]
    with active(name, "off" if task == "replay" else "cue"):
        if task == "replay":
            tic = time.monotonic()
            R.variants.replacement(scale.prepare, [("[1024:1120]", "[400:496]")])()
            scale.fit()
            seconds = time.monotonic() - tic
            out = HERE / ("fit_cost.json" if name == "pilot" else "alternate_fit_cost.json")
            out.write_text(
                json.dumps(dict(model=name, seconds=seconds, worlds=96, blocks=1440), indent=1) + "\n"
            )
            print("recompute and fit seconds", seconds)
        elif task == "test":
            with instrument.rename(name, "recal"):
                J.run(name, ["intact", "clean"])
        else:
            raise ValueError()
