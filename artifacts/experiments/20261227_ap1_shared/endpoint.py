"""GPU examination of both finished parents with the 25 December readout.

Read only the new parent's completed full file and AP1.5's own snapshot.
Store complete episodes for the paired scorer. No intervention in training.
"""

import time, sys, gc
import numpy as np
from forecast import ROOT, R
from spatial_read import context


def main(role):
    assert role in ("old", "new")
    base = ROOT / "artifacts" / "saccade_ap1_shared_craftax" / "p1_world1"
    assert (base / "latest.pt").samefile(base / "ckpt_10.pt")
    folder = "saccade_ap15" if role == "old" else "saccade_ap1_shared_craftax"
    checkpoint = ROOT / "artifacts" / folder / "p1_world1" / "ckpt_10.pt"
    torch, _, _, judge, m, cfg = context("cuda", role, 10)
    del m, cfg
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.set_per_process_memory_fraction(0.846)
    data = R / f"whole_{role}_10.npz"
    tic = time.monotonic()
    if not data.exists():
        temp = data.with_name(data.stem + "_working.npz")
        judge.read(checkpoint, temp)
        temp.replace(data)
    dst = R / f"spatial_cuda_{role}_10"
    dst.mkdir(exist_ok=True)
    with np.load(data) as f:
        x = f["rows"]
        assert np.isfinite(x).all() and np.array_equal(np.unique(x[:, 0]), np.arange(144))
        assert x.shape == (359081, 10)
        for i in range(144):
            np.savez_compressed(dst / f"{i:03d}.npz", rows=x[x[:, 0] == i], reader=f["reader"])
    print(
        role,
        "complete",
        round(time.monotonic() - tic, 2),
        "s",
        round(torch.cuda.max_memory_allocated() / 2**30, 3),
        "GiB",
    )


if __name__ == "__main__":
    main(sys.argv[1])
