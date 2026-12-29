"""Read the frozen spatial components on TRAIN 20. Do not train the world or any pose estimator."""

import time, sys, json
import torch, numpy as np
from base29 import RUN, HERE, GPU, TR, save, sha
import core29 as C
import read29 as R
import evaluate29 as E
import curve29 as curves
from sharing29 import check


@torch.no_grad()
def collect(config, agent):
    if GPU:
        TR.pin_kernels()
    model, head, arm, digest = E.opened(config, agent)
    programs = dict(E.source(), source=sha(__file__), curve=sha(HERE / "curve29.py"))
    signature = dict(model=digest, programs=programs)
    folder = RUN / f"risk-{agent}"
    folder.mkdir(exist_ok=True)
    tic = time.monotonic()
    for mode in ("clean", "good", "poor"):
        for j in range(0, 24, 2):
            check()
            path = folder / f"{mode}-{j}.npz"
            if path.exists():
                with np.load(path) as doc:
                    assert json.loads(str(doc["signature"])) == signature
                continue
            records = [(20, n, mode, 28439) for n in (j, j + 1)]
            data = C.block(records)
            hist = curves.without_drawing(model, head, arm, data)
            gap = 0.0
            if j == 0:
                at = torch.tensor([[7, 29, 179], [9, 33, 220]])
                full = R.replay(model, head, arm, data, at)[2]
                gap = max(
                    float((hist[k].float() - full[k].float()).abs().max())
                    for k in ("prior", "field", "noise", "posterior")
                )
                assert gap < 1.0e-5, gap
                del full
            with path.with_suffix(".part").open("wb") as f:
                np.savez(
                    f,
                    risk=hist["noise"].cpu().numpy(),
                    h=hist["field"].cpu().numpy(),
                    pose=data[1]["pose"].cpu().numpy(),
                    teacher=data[2].cpu().numpy(),
                    signature=json.dumps(signature),
                    gap=gap,
                    group=20,
                    j=j,
                    mode=mode,
                )
            path.with_suffix(".part").replace(path)
            del hist, data
            if j % 6 == 0:
                print(mode, j, gap, round(time.monotonic() - tic, 2), flush=True)
    save(f"risk_source_{agent}", signature)


if __name__ == "__main__":
    collect(*sys.argv[1:])
