"""Measure whether the neutral optical routine preserves both sides of the loss.
Publication is under no_grad. The causal prior score must remain differentiable.
"""

import copy
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch
import json
import torch
import during as X
import support
import refine
import scale
import exercise_time as A
import speed_test as S
from expected import R
import stable


def run():
    R.check()
    R.TR.pin_kernels()
    torch.cuda.set_per_process_memory_fraction(0.865)
    result = {}
    with stable.use(), support.use(), patch.object(scale, "CAL", X.after.CAL), A.context("cuda"):
        net, cfg, opt, world, streams = A.build("cuda", 2, 512)
        archive, _ = X.after.verify()
        net.load_state_dict(archive["model"])
        for j in range(2):
            with torch.no_grad():
                A.step(net, cfg, None, world, streams.next(64), j, update=False, chronology=True)
        init = copy.deepcopy(net.state_dict())
        assert world["h"].fact is not None and world["store"].t == 136
        data = streams.next(64)
        for g in opt.param_groups:
            g["lr"] = 0.0
        for arm in ("control", "neutral", "coupled", "reference_again"):
            net.load_state_dict(init)
            copy_state = copy.deepcopy(world)
            with patch.object(X.one_view, "solution", X.terms):
                ctx = (
                    refine.optical(True)
                    if arm == "neutral"
                    else X.one_view.use()
                    if arm == "coupled"
                    else nullcontext()
                )
                with ctx:
                    m, values = A.step(net, cfg, opt, copy_state, data, 1651, take=True, chronology=True)
            ag, camera = S.read(net)
            values["model_gradient"] = ag
            values["camera_gradient"] = camera
            values["score"] = torch.tensor([m["position"]])
            if arm == "control":
                base = values
            result[arm] = {k: S.relative(v, base[k]) for k, v in values.items()}
            print(arm, "prior", result[arm]["pre"], "derivatives", result[arm]["camera_gradient"], flush=True)
        for k in ("pre", "x", "picture", "score"):
            assert result["neutral"][k][1] < 2.0e-5
        for k in ("model_gradient", "camera_gradient"):
            assert result["neutral"][k][0] < 1.0e-3
        assert result["coupled"]["x"][1] > 1.0e-4
    Path(__file__).with_name("neutral_step.json").write_text(
        json.dumps(result, indent=1, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    run()
