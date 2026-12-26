"""A price check for withholding the learning signal to the existing key only.
This is explicitly a changed optimizer, for cost attribution. It retains all
forward work including per-field normalization, writes, and the same searches.
It does not answer the from-scratch fixed-key question.
"""

import torch, torch.nn.functional as F
from base import AS, MO


def seen(self, name, z, there):
    v = self.view[name].weight.detach()
    there = there.to(z.dtype)[..., None]
    return AS.unit((F.linear(z, v[:, :-1]) + there * v[:, -1]).unflatten(-1, (self.views, -1))).flatten(-2)


def world(self, loss):
    self.fields.felt.clear()
    loss.backward()


def step(self, opt):
    self.norm = torch.nn.utils.get_total_norm(self.grads, error_if_nonfinite=True)
    by = (self.cfg["motor"]["grad_clip"] / (self.norm + 1.0e-6)).clamp(max=1.0)
    for p, g in zip(self.params, self.grads):
        p.grad = g * by
    for p in self.views:
        assert p.grad is None
    self.opt.step()
    self.grads = self.pulls = None


def freeze(use):
    use(AS.Fields, "seen", seen)
    use(MO.Watcher, "world", world)
    use(MO.Watcher, "step", step)
