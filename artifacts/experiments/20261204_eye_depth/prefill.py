"""Batch the sensory and action-only work ahead of the live gaze scan."""
import importlib

import torch
from torch.nn import functional as F

D = importlib.import_module("artifacts.experiments.20261204_eye_depth.depth")
M = D.M


def static(den,p,v,rin,code,pa,depth):
    """No belief, current sharp pixels or future readings enter a frame's rows."""
    coarse = den.inp[0](p) + den.pos + den.kind[0]
    coarse = coarse + den.record_read(rin).to(coarse.dtype)
    light = (den.inp[2](v) + den.kind[2]).unsqueeze(-2)
    conditioning = den.cond(code,pa)
    mods = tuple(block.mod(F.silu(conditioning)).unsqueeze(2) for block in den.blocks[:depth])
    return coarse,light,*mods


def angles(den,device):
    i = torch.arange(M.N,device=device)
    spatial = torch.cat(((i % M.GRID)[:,None]*den.f_space, (i // M.GRID)[:,None]*den.f_space),-1)
    return torch.cat((spatial, spatial.new_zeros((1+den.K,spatial.shape[-1]))),0)[None,None]


def rotate(x,cos,sin):
    pair=x.float().unflatten(-1,(-1,2))
    a,b=pair.unbind(-1)
    return torch.stack((a*cos-b*sin,a*sin+b*cos),-1).flatten(-2).to(x.dtype)


def shared_projection(attn,h,spatial,temporal):
    q,k,v=(z.transpose(-3,-2) for z in attn.qkv(h).unflatten(-1,(3,attn.H,attn.hd)).unbind(-3))
    q,k=attn.qn(q),attn.kn(k)
    if not temporal:
        q,k=rotate(q,*spatial),rotate(k,*spatial)
    # For current-only time attention every query and key has the same
    # timestamp. Choosing relative phase zero preserves their dot products.
    return q,k,v


def look(den,depth,base,angle,memory,position,shared=None):
    """Same physical attention subgraph, with the unused current fine rows removed."""
    coarse, light, *mods = base
    x = torch.cat((coarse,light,memory[0] + den.kind[3]),-2)
    for block, values in zip(den.blocks[:depth],mods):
        shift,scale,gate,shift2,scale2,gate2 = values.chunk(6,-1)
        h = block.n1(x)*(1+scale)+shift
        if shared is not None:
            q,k,v=shared_projection(block.attn,h,shared,block.temporal)
        else:
            theta = angle
            if block.temporal:
                theta = (position*den.f_time)[None,None,None,:].expand(*h.shape[:-1],-1)
            q,k,v = block.attn.project(h,theta)
        x = x+gate*block.attn.attend(q,k,v)
        x = x+gate2*block.mlp(block.n2(x)*(1+scale2)+shift2)
    return D.local(den,x)
