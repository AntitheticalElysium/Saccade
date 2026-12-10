"""One shared Mamba forward with a second VJP confined to the belief weights."""
from contextlib import contextmanager
from functools import wraps
from unittest.mock import patch

import torch
from torch.nn.utils.stateless import _reparametrize_module
from saccade import train as T


class RoleRead(torch.autograd.Function):
    @staticmethod
    def forward(ctx, embeddings, outputs, *params):
        ctx.save_for_backward(embeddings, outputs, *params)
        return embeddings, outputs

    @staticmethod
    def backward(ctx, grad_embeddings, grad_outputs):
        embeddings, outputs, *params = ctx.saved_tensors
        grad = torch.autograd.grad((embeddings, outputs), params,
                                   (grad_embeddings,grad_outputs),
                                   allow_unused=True, retain_graph=True)
        return None, None, *grad


@contextmanager
def share(belief, dtype=None):
    """Intercept only the two native p1_losses belief calls."""
    embed_native = belief.percept_embed
    forward_native = belief.forward
    snapshot = {}

    def embed(percept, record=None):
        if not snapshot:
            snapshot["embedding"] = embed_native(percept,record)
            return snapshot["embedding"]
        params = [p for p in belief.parameters() if p.requires_grad]
        result, other = RoleRead.apply(snapshot["embedding"],snapshot["outputs"],*params)
        snapshot["other"] = other
        return result

    def forward(*args,**kwargs):
        if "other" in snapshot:
            return snapshot["other"],None
        output,new = forward_native(*args,**kwargs)
        snapshot["outputs"] = output
        return output,new

    # Under cached autocast both native paths accumulate gradients at the
    # *same cast parameter* before promoting the sum to the master dtype.
    # Preserve that rounding point across the two role-specific VJPs.
    overrides = {}
    if dtype is not None:
        for path, module in belief.named_modules():
            if isinstance(module, torch.nn.Linear) and module is not belief.memory_out:
                for name, param in module.named_parameters(recurse=False):
                    overrides[f"{path}.{name}"] = param.to(dtype)
    with _reparametrize_module(belief,overrides), patch.object(belief,"percept_embed",embed), patch.object(belief,"forward",forward):
        yield


_BASE = T.p1_losses


def install():
    @wraps(_BASE)
    def shared(model,chunk,carry,cache,targets,cfg,*rest,**kwargs):
        if not (cfg["losses"].get("route_by_role") and torch.is_grad_enabled()):
            return _BASE(model,chunk,carry,cache,targets,cfg,*rest,**kwargs)
        dtype = torch.bfloat16 if cache.is_cuda and cfg["p1"]["precision"]=="bf16_autocast" else None
        with share(model.belief,dtype):
            return _BASE(model,chunk,carry,cache,targets,cfg,*rest,**kwargs)
    T.p1_losses=shared
