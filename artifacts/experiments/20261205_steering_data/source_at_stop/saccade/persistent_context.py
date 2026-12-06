"""Retain the denoiser's committed observation stream across training chunks."""
import torch

from saccade import model as M


PARTS=("periphery","glimpse","lighting")


def empty(model,streams,prefix,device):
    state={k:model.record.zero(streams,device) for k in ("raw","noisy")}
    shapes=((M.N,),(M.G,),())
    for name,shape,projection in zip(PARTS,shapes,model.denoiser.inp):
        state[name]=torch.zeros(streams,prefix,*shape,projection.in_features,device=device)
    return state


def make_context(parts,shortcut,gen=None):
    tau=shortcut["context_signal"]/shortcut["k_max"]
    return M.context_noise(parts,tau,gen)


@torch.no_grad()
def advance(model,x0,fix,first,prefix,state,shortcut):
    """Full causal reads and a snapshot just before the next overlapped prefix."""
    new=make_context(tuple(x[:,prefix:] for x in x0),shortcut)
    context=tuple(torch.cat((state[name],x),1) for name,x in zip(PARTS,new))
    reads,after=model.record.scan(model.record.input(*context[:2],fix),first,state["noisy"])
    end=first.shape[1]-prefix
    carry={name:x[:,end:].detach() for name,x in zip(PARTS,context)}
    carry["noisy"]=after[:,end-1].detach()
    return context,reads,carry
