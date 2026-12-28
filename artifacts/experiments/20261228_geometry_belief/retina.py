"""Local camera data only. The exact sensor version and an existing image-only estimate of range.
All distances are local, steps are integrated from a free origin, the fourth channel never enters RGB.
"""

import numpy as np
import torch, hashlib, sys, time
from pathlib import Path
from survey import OUT

HERE = Path(__file__).parent.resolve()
ROOT = HERE.parents[2]
sys.path.append(str(HERE.parent / "20261228_sensed_place"))
import data_view, grade, optics

GROUPS = [*range(10, 21), 2, 3, 4, 5]


@torch.no_grad()
def run(groups):
    torch.set_num_threads(1)
    assert not torch.cuda.is_available()
    label = "noisy_2401_2400"
    model = grade.fetch(label).eval()
    sig = hashlib.sha256((data_view.OUT / f"{label}.pt").read_bytes()).hexdigest()
    print(label, sig)
    begin = time.monotonic()
    for g in groups:
        assert g in GROUPS
        dst = OUT / f"rays{g}.npz"
        if dst.exists():
            continue
        raw = torch.load(
            ROOT / f"artifacts/maze_v2/shard-{g:06}.pt", weights_only=False, map_location="cpu", mmap=True
        )["episodes"]
        assert len(raw) == 24 and all(ep["split"] == ("dev" if g < 6 else "train") for ep in raw)
        cache = data_view.OUT / f"rgb{g:02d}.pt"
        given = (
            torch.load(cache, weights_only=True, map_location="cpu", mmap=True) if cache.exists() else None
        )
        old = data_view.OUT / f"pred-{label}-{g}.npz"
        packed = []
        for j, ep in enumerate(raw):
            seq = ep["geometry"]
            local = seq[:, 12:336].reshape(-1, 81, 4)[..., 3]
            du = seq[:, -3:].clone()
            pose = optics.integrate(du.double()).float()
            assert pose[0].abs().max() < 1e-6
            frames = ep["observations"][..., :3].contiguous()
            if given is not None:
                rgb = given[j]
                assert torch.equal(rgb[:3], data_view.retina(frames[:3]))
            else:
                rgb = data_view.retina(frames).byte()
            d = torch.cat(
                [model.distance(v.float() / 255.0)[:, 1::3, 1::3].flatten(1) for v in rgb.split(80)]
            )
            assert d.shape == local.shape and d.isfinite().all()
            rgb0 = (
                rgb.unfold(2, 3, 3)
                .unfold(3, 3, 3)
                .float()
                .mean((-2, -1))
                .round()
                .byte()
                .reshape(len(frames), 3, 81)
                .transpose(1, 2)
            )
            packed.append(
                dict(
                    rgb=rgb0.numpy(),
                    correct=local.numpy(),
                    estimated=d.numpy(),
                    motion=du.numpy(),
                    pose=pose.numpy(),
                )
            )
        x = {k: np.stack([p[k] for p in packed]) for k in packed[0]}
        if old.is_file():
            y = np.load(old)["distance"]
            assert x["estimated"].shape == y.shape and np.abs(np.log(y / x["estimated"])).max() < 0.002
        with dst.with_suffix(".part").open("wb") as out:
            np.savez(out, **x, label=label, sha=sig)
        dst.with_suffix(".part").replace(dst)
        print(g, round(time.monotonic() - begin, 2), flush=True)
        del raw


if __name__ == "__main__":
    run(list(map(int, sys.argv[1:])) if sys.argv[1:] else GROUPS)
