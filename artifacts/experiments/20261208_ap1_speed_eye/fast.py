"""One AMP parameter refresh per acquisition pass, in the detached eye only."""
from copy import copy

import torch
from torch import nn

from saccade import gaze_rollout as GR, predictive_eye as PE


class EyeWeights:
    """Read the live world through private constant-address AMP linear/conv weights.

    The ordinary eye graph autocasts its FP32 parameters separately for every
    frame. No optimizer step can intervene inside one acquisition pass. Capture
    a BF16 weight address once and refresh its contents before each pass.
    Leave RMSNorm, state-space parameters, embeddings and LookHead at their
    original precision. Never swap parameters on the training model.
    """

    def __init__(self, model):
        self.original = []
        self.cached = []
        self.model = copy(model)
        self.model._modules = model._modules.copy()
        for name in ("belief", "perception", "denoiser"):
            self.model._modules[name] = self._clone(getattr(model, name))

    def _clone(self, module):
        if module is None or isinstance(module, GR.M.PlaceMemory):
            return module
        mirror = copy(module)
        mirror._modules = {k: self._clone(child) for k, child in module._modules.items()}
        if isinstance(module, (nn.Linear, nn.Conv2d)):
            mirror._parameters = module._parameters.copy()
            for name, source in module.named_parameters(recurse=False):
                if source.dtype == torch.float32:
                    dest = nn.Parameter(torch.empty_like(source, dtype=torch.bfloat16),
                                        requires_grad=False)
                    self.original.append(source)
                    self.cached.append(dest)
                    mirror._parameters[name] = dest
        return mirror

    @torch.no_grad()
    def refresh(self):
        torch._foreach_copy_(self.cached, self.original)


class CachedRollout(GR.Rollout):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.weights = EyeWeights(self.model) if self.autocast else None
        if self.weights is not None:
            self.model = self.weights.model

    @torch.no_grad()
    def __call__(self, *args, **kwargs):
        if self.weights is not None:
            self.weights.refresh()
        return super().__call__(*args, **kwargs)


def install():
    PE.Rollout = CachedRollout
