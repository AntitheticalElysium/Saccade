"""Action-only or relative-only teaching records. No ground truth leaves this boundary."""

from pathlib import Path
from contextlib import contextmanager
from unittest.mock import patch
from functools import lru_cache
import hashlib, sys, json
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
LAB = ROOT / "run"
W = ROOT.parent / "20261228_camera_world"
V = ROOT.parent / "20261228_maze_clock"
D = ROOT.parent / "20261228_sensed_place"
sys.path[:0] = [str(W), str(V), str(D)]
import pilot
import view_model as vm
import runtime as R
import session as S

SRC = R.D.episode_fields
PRIOR = D / "run/action_2401_2400.pt"
KINDS = ("odometer", "command")


def signature(f):
    with open(f, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


@lru_cache(None)
def policy():
    # Do not perturb the world's initial distribution.
    with torch.random.fork_rng(devices=[]):
        x = torch.load(PRIOR, map_location="cpu", weights_only=False)
        assert x["meta"]["args"]["mode"] == "action" and set(x["meta"]["streams"]) == {"rgb", "command"}
        m = vm.Local("action")
        m.load_state_dict(x["state"])
        m.eval().requires_grad_(False)
    assert not m.step.rgb and m.step.cmd
    return m.step


def noisy(u, shard, slot):
    """Instrument emulation on relative steps. Only the simulation accesses the accurate increments."""
    raw = u.double().numpy().copy()
    rnd = np.random.default_rng([924, shard, slot])
    assert not raw[0].any()
    length = np.linalg.norm(raw[1:, :2], axis=-1)
    chunk = np.floor(length.cumsum() / 20).astype(int)
    raw[1:, :2] += 0.02 * raw[1:, :2] * rnd.normal(size=(int(chunk.max()) + 1, 1))[chunk] + 0.02 * length[
        :, None
    ] * rnd.normal(size=(len(length), 2))
    raw[1:, 2] += np.deg2rad(1.0) * np.sqrt(length / 100) * rnd.normal(size=len(length))
    return torch.from_numpy(raw).float()


@torch.no_grad()
def sense(ep, kind, source):
    if kind == "odometer":
        return noisy(source["geometry"][:, -3:], ep.shard, ep.slot)
    assert kind == "command"
    steps = source["actions_taken"].long()
    earlier = vm.command_order(steps)
    assert earlier.shape == (ep.T, 8) and torch.equal(earlier[:, -1], steps)
    return torch.cat([torch.zeros(1, 3), policy()(actions=earlier)], 0)


@lru_cache(None)
def measured(ep, kind):
    field = SRC(ep)
    x = sense(ep, kind, field)
    assert x.shape == (ep.T + 1, 3) and not x[0].any() and x.isfinite().all()
    return x


def masked(ep, kind):
    real = SRC(ep)
    # Restrict this function's callers to the public input fields.
    fields = {k: real[k] for k in ["actions_taken", "asked", "rewards", "terminated"]}
    return dict(fields, geometry=measured(ep, kind), observations=real["observations"][..., :3])


@contextmanager
def use(kind):
    assert kind in KINDS

    def pose(_, ep, t):
        x = np.zeros((len(t), R.M.SP.SIZE), np.float32)
        x[:, -3:] = measured(ep, kind).numpy()[t]
        return x

    with (
        patch.object(R.D, "episode_fields", lambda ep: masked(ep, kind)),
        patch.object(R.D, "position", pose),
    ):
        yield


def audit():
    first = R.D.load_split(R.configuration())["train"][:512]
    assert not any(SRC(ep)["split"] != "train" for ep in first)
    sample = first[:8]
    rng = torch.random.get_rng_state()
    results = {}
    for kind in KINDS:
        with use(kind):
            streams = R.D.Streams(sample, 8, 8, seed=188, sensor=None)
            a = streams.next(64)
            b = streams.next(64)
            assert a["frames"].shape == (8, 72, 63, 63, 3)
            assert not a["position"][..., :-3].any()
            assert np.all(a["felt"][..., :3] == a["position"][..., -3:])
            assert np.array_equal(b["felt"][:, :8], a["felt"][:, -8:])
            tape, ref = S.instrument(b, "cpu", 0.04, 123)
            assert "position" not in tape and tape["frames"].shape[-1] == 3
            assert np.array_equal(ref.numpy(), b["felt"][:, 8:, :3])
            assert not np.array_equal(ref.numpy(), tape["felt"][:, 8:, :3])
            trace = np.stack([measured(ep, kind).numpy() for ep in sample])
            assert np.isfinite(trace).all()
            if kind == "command":
                for ep in sample:
                    actions = SRC(ep)["actions_taken"].clone()
                    permitted = sense(ep, kind, dict(actions_taken=actions))
                    assert torch.equal(permitted, measured(ep, kind))
                    actions[437:] = (actions[437:] + 1) % 6
                    changed = sense(ep, kind, dict(actions_taken=actions))
                    assert torch.equal(changed[:438], permitted[:438]) and not torch.equal(
                        changed[438:], permitted[438:]
                    )
                print("actions only, causal through 437")
            truth = np.stack([SRC(e)["geometry"][:, -3:].numpy() for e in sample])
            discrepancy = np.mean(np.linalg.norm(truth[..., :2] - trace[..., :2], axis=-1))
            assert discrepancy > 0.0001
            results[kind] = dict(
                previous=list(a["frames"].shape),
                step_difference=float(discrepancy),
                samples=len(sample),
                same_random=torch.equal(torch.random.get_rng_state(), rng),
            )
            assert results[kind]["same_random"]
    results["command_source"] = signature(PRIOR)
    print(results)
    (ROOT / "sensors.json").write_text(json.dumps(results, indent=1) + "\n")


if __name__ == "__main__":
    audit()
