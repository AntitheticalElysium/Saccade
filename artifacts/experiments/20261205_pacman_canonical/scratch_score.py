"""Compare the exact held-key gate at matching from-scratch training budgets."""
import numpy as np
import torch

from . import held as H
from .scratch import OUT, PERSISTENT_OUT, REFERENCE


def reader(checkpoint,tag,directory):
    path=directory/f"tracker_{tag}_05.pt"
    if path.exists():
        net=H.R.Tracker().to(H.DEV).eval()
        net.load_state_dict(torch.load(path,map_location=H.DEV,weights_only=True))
        return net
    cfg=checkpoint["cfg"]
    model=H.M.M0(cfg).to(H.DEV).eval().requires_grad_(False)
    model.load_state_dict(checkpoint["model"])
    eps=H.D.load_split(cfg)["train"]
    rng=np.random.default_rng(122946)
    p=[]
    y=[]
    with np.load(H.OUT.parents[1]/"20261204_pacman_corpus_v2/run/positions_v2.npz") as t:
        lengths=np.r_[0,np.cumsum(t["lengths"])]
        index={str(k):i for i,k in enumerate(t["keys"])}
        pos=t["pos"]
    with torch.no_grad(), H.TR.autocast(H.DEV,cfg):
        for i in rng.permutation(len(eps)):
            ep=eps[i]
            if ep.T<160:
                continue
            a=int(rng.integers(ep.T-96))
            x=H.D.frames_of(ep,a,a+95)
            data=torch.from_numpy(x).to(H.DEV)
            features,_=model.perception.periphery(data)
            p.append(features.cpu().half())
            left=lengths[index[ep.key]]+a
            y.append(pos[left:left+96])
            if len(p)==64:
                break
    del model
    assert len(p)==64
    tracker=H.R.fit_tracker(torch.cat(p),np.concatenate(y),steps=2400)
    torch.save(tracker.state_dict(),path)
    return tracker


def main():
    torch.set_num_threads(2)
    persistent="--persistent" in H.ARGS
    if "--smoke" in H.ARGS:
        source=torch.load(REFERENCE,map_location="cpu",weights_only=False)
        H.evaluate(source["cfg"],source,"persistent_half",scratch_state=source["model"],smoke=True)
        return
    directory=PERSISTENT_OUT if persistent else OUT
    native=torch.load(REFERENCE.with_name("ckpt_05.pt"),map_location="cpu",weights_only=False)
    scratch=torch.load(directory/"ckpt_05.pt",map_location="cpu",weights_only=False)
    assert native["state"]["frames"]==scratch["state"]["frames"]
    readers={k:reader(ck,k,directory) for k,ck in (("native",native),("scratch",scratch))}
    mode="persistent_half" if persistent else "scratch_half"
    H.evaluate(native["cfg"],native,mode,scratch_state=scratch["model"],refit_readers=readers)


if __name__=="__main__":
    main()
