"""Use only the measured prefix and make intervention tapes strictly chronological."""

from unittest.mock import patch

import numpy as np
import torch

import arm


def instrument(chunk, dev, noise=0.0, seed=21):
    """One draw per quantity at a fixed time, also for still frames.
    Extra error is applied to recorded steps only, never to the teacher.
    The caller supplies the previous actual felt movements separately.
    """
    pre = 8
    tape = arm.S.chunk_map(chunk)
    assert "position" not in tape and tape["frames"].shape[-1] == 3
    step = tape["felt"][:, pre:, :3].copy()
    first = tape["first"][:, pre:]
    assert not np.any(step[first])
    felt = tape["felt"].copy()
    felt[:, :pre, :3] = 0.0
    n, t = first.shape
    if np.any(np.asarray(noise) > 0):
        levels = np.broadcast_to(np.asarray(noise, dtype=np.float64), (n,))[:, None]
        shift = step[..., :2]
        speed = np.linalg.norm(shift, axis=-1)
        cumulative = np.cumsum(speed, axis=1, dtype=np.float64)
        origin = np.maximum.accumulate(np.where(first, cumulative, 0.0), axis=1)
        section = np.floor((cumulative - origin) / 20.0)
        start = first.copy()
        start[:, 0] = True
        start[:, 1:] |= section[:, 1:] != section[:, :-1]
        since = np.maximum.accumulate(np.where(start, np.arange(t), 0), axis=1)
        # T first, so that a longer interval has the same earlier samples.
        tape_noise = np.random.default_rng(seed).standard_normal((t, n, 4)).transpose(1, 0, 2)
        slip = np.take_along_axis(tape_noise[:, :, 0], since, 1)
        felt[:, pre:, :2] += levels[..., None] * (
            shift * slip[..., None] + speed[..., None] * tape_noise[:, :, 1:3]
        )
        felt[:, pre:, 2] += np.deg2rad(levels * 100) * np.sqrt(speed / 100) * tape_noise[:, :, 3]
    return dict(tape, felt=felt), torch.as_tensor(step, device=dev)


class Engine(arm.Engine):
    def acquire(self, streams, length, index):
        # Previous movement values have already been recorded in the camera
        # history. Retain them across restart, instead of reading clean values
        # from the data stream's prefix, even for inactive consumers.
        with patch.object(arm.S, "instrument", instrument):
            tape = super().acquire(streams, length, index)
        felt = arm.M.SP.motion(self.history.ring).detach().cpu().numpy()
        assert felt.shape == (16, 8, 3)
        tape["felt"][:, :8, :3] = felt
        tape["position"][:, :8, -3:] = felt
        return tape
