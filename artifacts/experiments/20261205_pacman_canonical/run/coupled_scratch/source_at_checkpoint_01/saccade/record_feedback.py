"""Train the denoiser on its own newest record-write errors from real states."""
import torch

from saccade import model as M


def write_difference(record,residual):
    """Contribution of a changed observation to the newest record read."""
    value=residual.float()[...,None]*record.b
    return torch.cat((value.real.flatten(-2),value.imag.flatten(-2)),-1)


def replace_latest(record, history, delta, first, valid, episode, chosen):
    """Intervene on the newest write, preserving the other modes and history."""
    valid_link=(valid[:,1:] & valid[:,:-1] & ~first[:,1:] & (episode[:,1:]==episode[:,:-1]) & chosen)
    resid=delta[:,:-1].float()*valid_link[...,None,None]
    change=write_difference(record,resid)
    return torch.cat((history[:,:1],history[:,1:]+change),1)


def paired_prediction(den,x0,args,context_signal,clamp):
    """Two shortcut steps from pure noise, each queried on the same factual past."""
    tau=context_signal/den.k_max
    real=tuple(tau*z+(1-tau)*torch.randn_like(z) for z in x0)
    p=torch.randn_like(x0[0],dtype=torch.float32)
    v=torch.randn_like(x0[2],dtype=torch.float32)
    g=torch.zeros_like(x0[1])
    def code(signal,step):
        return torch.full_like(args[0],M.shortcut_code(signal,step,den.k_max))
    context=code(context_signal,den.k_max.bit_length()-1)
    for i in (0,1):
        q=code(i*den.k_max//2,1)
        one=den.estimate(real,(p,g,v),(context,q),*args)
        if i==0:
            p=.5*(p+one[0].clamp(-clamp,clamp))
            v=.5*(v+one[2].clamp(-clamp,clamp))
    return one[0]


@torch.no_grad()
def training_record(model,x0,data,memory,cfg):
    """A matched-source denoising estimate replaces one write per selected read."""
    den,rec=model.denoiser,model.record
    spec=cfg["record"]["feedback_training"]
    if rec.fovea or den.place is not None:
        raise ValueError("The feedback pilot requires the coarse record without place stores")
    s=cfg["perception"]["periphery"]["tanh_clamp"]
    args=(data["prev_action"],memory,data["fixation"],data["episode"],data["valid"])
    if spec.get("paired_teacher"):
        pred=paired_prediction(den,x0,args,cfg["edm"]["shortcut"]["context_signal"],s)
    else:
        signal=spec["teacher_signal"]
        tau=signal/den.k_max
        x=tuple(tau*z+(1-tau)*torch.randn_like(z) for z in x0)
        code=torch.full_like(args[0],M.shortcut_code(signal,den.k_max.bit_length()-1,den.k_max))
        pred=den(x,code,*args)[0]
    p=pred.float().clamp(-s,s)
    chosen=torch.rand_like(data["valid"][:,1:],dtype=torch.float32)<spec["probability"]
    return replace_latest(rec,memory[1],p-x0[0].float(),data["first"],data["valid"],data["episode"],chosen)
