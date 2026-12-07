"""Causal correlation for the frozen demo's initial physical diffusion noise."""
from math import sqrt
from unittest.mock import patch

import torch


class PhysicalNoise:
    """Maintain a standard Gaussian marginal and preserve each frame's random draw count."""

    def __init__(self, correlation=.96):
        self.correlation = correlation
        self.innovation = sqrt(1 - correlation**2)
        self.previous = [None, None]

    def sample(self, native, denoiser, shapes, action, memory, fixation, cache, cfg, gen=None, **kwargs):
        if gen is None:
            raise ValueError("The demo sampler requires the session's explicit random generator")
        original = torch.randn
        seen = 0

        def draw(*args, **options):
            nonlocal seen
            value = original(*args, **options)
            if options.get("generator") is gen and seen < 2:
                last = self.previous[seen]
                if last is not None:
                    value = self.correlation * last + self.innovation * value
                self.previous[seen] = value.clone()
                seen += 1
            return value

        # The native sample's first two draws initialize periphery and lighting.
        # Fresh context and fine-crop noise still use their original draws.
        with patch.object(torch, "randn", draw):
            result = native(denoiser, shapes, action, memory, fixation, cache, cfg, gen, **kwargs)
        if seen != 2:
            raise RuntimeError("The native physical-noise draw contract changed")
        return result
