"""Selective activation checkpointing at precisely the denoiser SDPA calls."""
from contextlib import contextmanager
from contextvars import ContextVar

import torch
from torch.nn import functional as F
from torch.utils.checkpoint import create_selective_checkpoint_contexts

from saccade import model as M


_ACTIVE = ContextVar("checkpoint_sdpa", default=None)
_NATIVE_CHECKPOINT = M.checkpoint
_NATIVE_ATTENTION = F.scaled_dot_product_attention
_SAVE = [
    torch.ops.aten._scaled_dot_product_flash_attention.default,
    torch.ops.aten._scaled_dot_product_flash_attention_for_cpu.default,
    torch.ops.aten._scaled_dot_product_efficient_attention.default,
    torch.ops.aten._scaled_dot_product_cudnn_attention.default,
]


@contextmanager
def _phase(entries, replay):
    local = _ACTIVE.set((entries, replay))
    try:
        yield
    finally:
        _ACTIVE.reset(local)


def _contexts():
    entries = []
    return _phase(entries, False), _phase(entries, True)


def _attention(*args, **kwargs):
    active = _ACTIVE.get()
    if active is None:
        return _NATIVE_ATTENTION(*args, **kwargs)
    entries, replay = active
    if replay:
        mode = entries.pop(0)
    else:
        mode, cached = create_selective_checkpoint_contexts(_SAVE)
        entries.append(cached)
    with mode:
        return _NATIVE_ATTENTION(*args, **kwargs)


def install(temporal_only=False):
    """Install once per benchmark process, leaving inference and the store solves intact."""
    def selective(function, *args, **kwargs):
        defaults = getattr(function, "__defaults__", None)
        block = defaults[0] if defaults else None
        if not isinstance(block, M.Block) or kwargs.get("use_reentrant") is not False:
            return _NATIVE_CHECKPOINT(function, *args, **kwargs)
        if not torch.is_grad_enabled():
            return function(*args)
        # Denoiser blocks contain no random ops. Input noise is supplied by shortcut_loss.
        kwargs["preserve_rng_state"] = False
        if block.temporal or not temporal_only:
            kwargs["context_fn"] = _contexts
        return _NATIVE_CHECKPOINT(function, *args, **kwargs)

    M.checkpoint = selective
    F.scaled_dot_product_attention = _attention


def restore():
    M.checkpoint = _NATIVE_CHECKPOINT
    F.scaled_dot_product_attention = _NATIVE_ATTENTION
