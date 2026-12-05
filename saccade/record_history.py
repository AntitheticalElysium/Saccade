"""Separate the recent attention window from older linear record state."""
import torch


def age_record(record,history,steps):
    """Advance a record through `steps` of zero innovation."""
    widths=((record.a,record.channels),(record.a_f,record.fovea))
    pieces=[]
    offset=0
    for pole,channels in widths:
        if channels==0:
            continue
        size=channels*len(pole)
        old=torch.complex(history[...,offset:offset+size],history[...,offset+size:offset+2*size])
        new=old.unflatten(-1,(channels,-1))*pole.pow(steps)
        pieces.extend((new.real.flatten(-2),new.imag.flatten(-2)))
        offset+=2*size
    return torch.cat(pieces,-1)


def older_reads(record,history,episode,valid,window):
    """Read exactly the history before the observation window."""
    if window==0:
        return history
    if window>=history.shape[1]:
        return torch.zeros_like(history)
    accepted=valid[:,:-window]&(episode[:,window:]==episode[:,:-window])
    older=age_record(record,history[:,:-window],window).masked_fill(~accepted[...,None,None],0)
    return torch.cat((torch.zeros_like(history[:,:window]),older),1)
