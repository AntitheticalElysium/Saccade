"""Two additional camera parameters inside the optical data-only fit.
No camera pose, depth, heading or camera metadata labels.
"""

import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace
import torch
from fit import dataset
from view_model import Local, fitstep
import optics as O
import data_view as D

HERE = Path(__file__).parent
SETTINGS = (("fixed", 32.0), ("learn", 32.0), ("learn", 50.0))


def label(mode, key, f):
    return f"lens_{mode}_{key}_{int(f)}"


def run(mode, key, f):
    stamp = label(mode, key, f)
    dst = D.OUT / (stamp + ".pt")
    assert not dst.exists()
    v = SimpleNamespace(mode=mode, seed=2401, n=2400, batch=48, lr=0.002)
    torch.manual_seed(v.seed)
    # Override lens parameters before constructing even the input ray basis.
    O.FOCAL = f
    O.C, O.S = 1.0, 0.0
    net = Local(mode)
    lens = torch.tensor([math.log(f), 0.0], requires_grad=key == "learn")
    parameters = [*net.parameters(), lens]
    opt = torch.optim.AdamW(
        [dict(params=parameters[:-1]), dict(params=[lens], weight_decay=0.0)], lr=v.lr, weight_decay=0.001
    )
    g = torch.Generator().manual_seed(v.seed * 1009 + 19)
    data = dataset(mode, "cpu")
    x = data["rgb"]

    def rays():
        O.FOCAL = lens[0].exp()
        O.C, O.S = lens[1].cos(), lens[1].sin()
        net.distance.ray = O.rays(9, "cpu")[None]

    history = []
    for i in range(1, v.n + 1):
        lane = torch.randint(len(x), (v.batch,), generator=g)
        t = torch.randint(x.shape[1] - 1, (v.batch,), generator=g)
        images = torch.stack([x[lane, t], x[lane, t + 1]], 1).float() / 255.0
        u = data["instrument"][lane, t + 1] if "instrument" in data else None
        opt.zero_grad(set_to_none=True)
        rays()
        loss, stats = fitstep(net, images, None, u)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
        lr = v.lr * min(1.0, (i + 32) / 100.0, 0.2 + 2 * (1.0 - i / v.n))
        for group in opt.param_groups:
            group["lr"] = lr
        opt.step()
        if i == 1 or i % 200 == 0:
            history.append(
                dict(
                    step=i,
                    f=float(lens[0].detach().exp()),
                    tilt=math.degrees(lens[1].detach().item()),
                    loss=float(loss.detach()),
                    coverage=float(stats[1]),
                )
            )
            print(stamp, history[-1], flush=True)
    with torch.no_grad():
        rays()
    meta = dict(args=vars(v), history=history, start=f, kind=key, source=list(data))
    torch.save(dict(meta=meta, state=net.state_dict()), dst.with_suffix(".partial"))
    dst.with_suffix(".partial").replace(dst)
    (HERE / (stamp + ".json")).write_text(json.dumps(meta, indent=1, allow_nan=False) + "\n")


if __name__ == "__main__":
    torch.set_num_threads(1)
    if sys.argv[1] == "train":
        for mode in ("video", "noisy"):
            for key, f in SETTINGS:
                if not (D.OUT / (label(mode, key, f) + ".pt")).exists():
                    run(mode, key, f)
    else:
        raise ValueError()
