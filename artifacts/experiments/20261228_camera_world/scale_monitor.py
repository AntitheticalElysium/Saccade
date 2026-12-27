"""Camera monitor with confidence supplied by the already computed context pass.
Only measurements from a completed packet. No recalibration or calls to the simulator.
"""

from pathlib import Path
import json
import sys
import numpy as np
from unittest.mock import patch
import torch
import scale
import online
from expected import R, S
import monitor

HERE = Path(__file__).resolve().parent


@torch.no_grad()
def response(model, saved, u, action):
    head = model.movement
    # Command at t and sensed movement into t, assessed against movement
    # into t+1 after t+1 has been seen. The last action has no available target.
    length = action.shape[1]
    assert u.shape[1] == length
    hidden = saved[:, -length:-1].flatten(0, 1)
    h = head.features(hidden, action[:, :-1].reshape(-1), u[:, :-1].flatten(0, 1))
    target = u[:, 1:].flatten(0, 1)
    with torch.autocast(u.device.type, enabled=False):
        k = ((target - head.lo) / head.width).floor().long().clamp(0, head.bins - 1)
    logits = torch.stack([head.logits(h, j, target[:, :j]) for j in range(3)], 1)
    with torch.autocast(u.device.type, enabled=False):
        z = logits.log_softmax(-1)
        n = -z.gather(2, k[..., None])[..., 0]
        e = -(z * z.exp()).sum(-1)
        excess = n - e
        x = torch.cat([n.log1p(), e.log1p(), excess.sign() * excess.abs().log1p()], 1)
        return x.reshape(len(u), length - 1, 9).mean(1)


def run(name, kind="frozen"):
    R.check()
    R.TR.pin_kernels()
    torch.cuda.set_per_process_memory_fraction(0.862)
    use = scale.use if kind == "frozen" else online.active
    ck = torch.load(
        HERE / "run" / ("pilot.pt" if kind == "frozen" else "online.pt"),
        map_location="cpu",
        mmap=True,
        weights_only=False,
    )
    read = []

    def record(model, chosen, ev, c, sl):
        ev.next.fact = response(model, chosen[0], ev.u, c["action"][:, sl])
        ev.next.source = c["world"][:, sl][:, -1]
        read.append(ev.factor[:, :, 0].clone())

    observed = R.variants.replacement(
        monitor.case,
        [
            ("        model.denoiser(\n", "        captured=[]\n        model.denoiser(\n"),
            (
                "            run,\n        )",
                "            run,hidden=captured,\n        )\n        record(model,captured,event,c,sl)",
            ),
        ],
        record=record,
    )
    with use("cue"), patch.object(monitor, "case", observed):
        cfg = ck["cfg"]
        net = R.M.M0(cfg)
        net.sensor = S.Camera()
        net.load_state_dict(ck["model"])
        net.cuda().eval()
        net.denoiser.place.fields.watching = False
        small = name.endswith("check")
        result = monitor.read(net, cfg, 4 if small else None, small)
    observations = torch.cat([q.flatten() for q in read]).cpu().numpy()
    if not small:
        assert len(observations) == 48048
    result.update(
        timescale=dict(
            mean=float(observations.mean()),
            quantiles=np.quantile(observations, [0.0, 0.025, 0.25, 0.5, 0.75, 0.975, 1.0]).tolist(),
        )
    )
    print(result)
    (HERE / (name + ".json")).write_text(json.dumps(result, indent=1, allow_nan=False) + "\n")


if __name__ == "__main__":
    run(*sys.argv[1:])
