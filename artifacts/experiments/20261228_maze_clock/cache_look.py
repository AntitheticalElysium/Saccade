"""Cache only the eye rollout graph's cast, no-grad weights for one unchanged learner.
Weights stay part of the FP32 model. The scratch buffers are refreshed on every call.
"""

from unittest.mock import patch
from saccade import gaze_rollout as eye
import torch
from torch import nn
from torch.nn import functional as F


def apply(use):
    old = eye.Rollout.__call__
    linear = nn.Linear.forward

    @torch.no_grad()
    def with_cast(self, *a, **kw):
        if not self.autocast or self.device.type != "cuda":
            return old(self, *a, **kw)
        if not hasattr(self, "_look_pairs"):
            # On the first warm-up record the only matrices the graph uses in autocast.
            self._look_pairs = {}
        pack = self._look_pairs
        if pack:
            torch._foreach_copy_(list(pack.values()), list(pack))

        def convert(p):
            if p is None or p.dtype != torch.float32:
                return p
            if p not in pack:
                assert not torch.cuda.is_current_stream_capturing()
                pack[p] = p.detach().to(torch.bfloat16)
            return pack[p]

        def local(m, x):
            if torch.is_autocast_enabled("cuda") and x.device.type == "cuda":
                assert torch.get_autocast_dtype("cuda") == torch.bfloat16
                return F.linear(x, convert(m.weight), convert(m.bias))
            return linear(m, x)

        with patch.object(nn.Linear, "forward", local):
            return old(self, *a, **kw)

    use(eye.Rollout, "__call__", with_cast)
