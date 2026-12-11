"""Attach a stable identity to the donor already selected by the canonical learned alignment."""
import inspect
import textwrap
from types import MethodType
import torch
from saccade import model as M


def phase_tag(location,pos):
    # Use the exact learned two-input linear map in a single fixed arithmetic
    # order independent of the GEMM batch shape. This tag is never a similarity.
    with torch.autocast(pos.device.type,enabled=False):
        p=pos.double();w=location.W.double()
        x=(p[...,0,None]*w[:,0]+p[...,1,None]*w[:,1]).float()
        return torch.where(x==0,0.,x)


def enable(mem):
    src=inspect.getsource(M.PlaceMemory.route)
    old="return supported, Aligned(rows[:, 0], rows[:, 1], rows[:, 2], rows[:, 3], group, bounds, key[:, 1],\n                                  loc.phase(rows[at, 5:7]))"
    assert src.count(old)==1
    new=old.replace("return supported, Aligned","selected = Aligned")+'''
        selected.source_tag = phase_tag(loc,rows[at,5:7])
        return supported, selected'''
    ns=dict(vars(M),phase_tag=phase_tag)
    exec(compile(textwrap.dedent(src.replace(old,new)),'<route with address identity>','exec'),ns)
    mem.route=MethodType(ns['route'],mem);mem.stable_source_tags=True
