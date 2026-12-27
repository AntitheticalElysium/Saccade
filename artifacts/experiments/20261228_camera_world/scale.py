"""Small matched likelihood calibration using only the existing movement prediction.
No chart positions, outcome teaching, interference with the prior under grading or oracle input.
"""

from pathlib import Path
import json
import sys
import numpy as np
import torch
from contextlib import contextmanager
from unittest.mock import patch
import lagged
import instrument
from expected import R, S, local, judge as J
import exercise_time as A

Physical = local.Camera
HOME = Path(__file__).resolve().parent
SOURCE = J.ROOT / "pilot.pt"
TRAIN = J.ROOT / "local_likelihood.npz"
CAL = HOME / "noise_read.json"


class Scalar(lagged.Delayed):
    mode = "off"

    def __init__(self):
        Physical.__init__(self)
        if self.mode != "off":
            d = json.loads(CAL.read_text())
            for k in ("mean", "std", "line", "constant"):
                self.register_buffer("fit_" + k, torch.tensor(d[k], dtype=torch.float32), persistent=False)

    def collect(self, h, worlds, shape):
        q = getattr(h, "fact", None)
        value = worlds.new_ones(worlds.shape, dtype=torch.float32)
        if self.mode != "off" and q is not None:
            if self.mode == "fixed":
                s = self.fit_constant.expand(len(q))
            else:
                cue = q if self.mode != "offset" else q.roll(1, 0)
                x = (cue - self.fit_mean) / self.fit_std
                s = (self.fit_line[0] + (x * self.fit_line[1:]).sum(-1)).clamp(-5.0, 5.0).exp()
            value = torch.where(worlds == h.source[:, None], s[:, None], value)
        if len(value) * 2 == shape:
            value = torch.cat([value, value])
        self.factor = value[..., None].expand(-1, -1, 2)


@contextmanager
def use(code):
    with patch.object(lagged, "Delayed", Scalar), patch.object(Scalar, "mode", code), lagged.installed():
        yield


def disturb(x, scale, seed):
    # Use the pilot's own disturbance rule, with each local record disturbed once.
    # Only the step input itself has meaning inside instrument().
    n, t = x.shape[:2]
    raw = np.pad(x, ((0, 0), (8, 0), (0, 0)))
    first = np.zeros(raw.shape[:2], bool)
    first[:, 8] = True
    supply = dict(felt=raw, first=first, frames=np.zeros((*raw.shape[:2], 1, 1, 3), np.uint8))
    c, original = S.instrument(supply, "cpu", scale, seed)
    assert np.array_equal(x, original.numpy())
    return c["felt"][:, 8:]


@torch.no_grad()
def prepare():
    R.check()
    R.TR.pin_kernels()
    torch.cuda.set_per_process_memory_fraction(0.861)
    assert not TRAIN.exists()
    ck = torch.load(SOURCE, map_location="cpu", weights_only=False, mmap=True)
    cfg = ck["cfg"]
    net = R.M.M0(cfg)
    net.sensor = S.Camera()
    net.load_state_dict(ck["model"])
    net.eval().cuda().requires_grad_(False)
    net.denoiser.place.fields.watching = False
    episodes = R.D.load_split(cfg)["train"][1024:1120]
    assert len(episodes) == 96 and all(ep.T == 1000 for ep in episodes)
    src = np.stack([R.D.episode_fields(ep)["geometry"][:, -3:].numpy() for ep in episodes])
    sigma = np.random.default_rng(6241).permutation(np.tile(np.arange(8) * 0.01, 12))
    drift = disturb(src, sigma, 403)
    u = torch.from_numpy(drift).cuda()
    vx, vt = Physical.noise(net.sensor, u)
    scale = torch.stack((vx, vx, vt), -1).cpu().numpy()
    delta = (drift - src).astype(np.float64)
    ux = ((delta * delta) / scale).mean(-1)
    assert np.isfinite(ux).all() and (ux[sigma == 0] == 0).all()
    features = []
    targets = []
    blocks = []
    ids_all = []
    with A.context("cuda"):
        for begin in range(0, 96, 4):
            ids = np.arange(begin, begin + 4)
            b = J.blank(net, len(ids))
            walk = J.package(episodes, ids + 0)
            for offset in range(0, 960, 64):
                raw = J.actual(walk(offset), drift, src, ids, offset)
                A.step(
                    net,
                    cfg,
                    None,
                    b,
                    raw,
                    17211 + begin * 100 + offset,
                    update=False,
                    noise=0.0,
                    chronology=True,
                )
                assert (b["h"].source.cpu().numpy() == ids + 302).all()
                features.append(b["h"].fact.cpu().numpy())
                targets.append(ux[ids, offset + 1 : offset + 64].mean(-1))
                blocks.append(np.full(4, offset))
                ids_all.append(ids)
            del b
            print("collected", begin + 4, flush=True)
    with TRAIN.with_suffix(".partial").open("wb") as f:
        np.savez_compressed(
            f,
            x=np.concatenate(features),
            y=np.concatenate(targets),
            indices=np.concatenate(ids_all),
            start=np.concatenate(blocks),
            amplitude=sigma,
            source=np.array([[e.shard, e.slot] for e in episodes]),
        )
    TRAIN.with_suffix(".partial").replace(TRAIN)


def fit():
    from scipy.optimize import minimize

    with np.load(TRAIN) as f:
        x = f["x"].astype(np.float64)
        y = f["y"]
        i = f["indices"]
        a = f["amplitude"][i]
        pairs = f["source"].tolist()
    assert len(y) == 1440 and len(x) == len(i) and np.min(y) >= 0.0
    mean = x.mean(0)
    std = x.std(0)
    features = np.column_stack([np.ones(len(y)), (x - mean) / std])

    def score(b):
        unc = features @ b
        z = np.clip(unc, -5, 5)
        m = y * np.exp(-z)
        cost = (z + m).mean() + 0.001 * b[1:] @ b[1:]
        grad = features.T @ ((1.0 - m) * (z == unc)) / len(y)
        grad[1:] += 0.002 * b[1:]
        return cost, grad

    constant = float(y.mean())
    start = np.r_[np.log(constant), np.zeros(9)]
    result = minimize(score, start, jac=True, method="L-BFGS-B", options=dict(ftol=1.0e-11, maxiter=400))
    assert result.success and result.fun < score(start)[0]
    z = np.clip(features @ result.x, -5, 5)
    diagnostics = dict()
    for value in np.unique(a):
        mask = a == value
        pred = np.exp(z[mask])
        diagnostics[f"{value:.2f}"] = dict(
            observed=float(y[mask].mean()),
            geometric=float(np.exp(z[mask].mean())),
            avg=float(pred.mean()),
            q=np.quantile(pred, [0.1, 0.5, 0.9]).tolist(),
        )
    details = dict(
        episodes=pairs,
        blocks=len(i),
        mean=mean.tolist(),
        std=std.tolist(),
        line=result.x.tolist(),
        constant=constant,
        constant_score=float(score(start)[0]),
        calibration_score=float(result.fun),
        in_sample=diagnostics,
    )
    print("scores", details["constant_score"], result.fun, "constant", constant)
    print(diagnostics)
    CAL.write_text(json.dumps(details, indent=1, allow_nan=False) + "\n")


def test(mode):
    name = dict(cue="scaled", fixed="fixed", offset="offset")[mode]
    with use(mode), instrument.rename("pilot", name):
        J.run("pilot", J.TESTS if mode == "cue" else ["clean", "intact"])


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "train":
        with use("off"):
            prepare()
        fit()
    elif mode == "fit":
        fit()
    elif mode == "test":
        test(sys.argv[2])
    elif mode == "check":
        import stream_check

        with use("cue"), patch.object(S.M.Movement, "verify_cue", True, create=True):
            stream_check.run("scaled_check")
    else:
        raise ValueError()
