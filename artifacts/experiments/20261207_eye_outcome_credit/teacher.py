"""Experiment-only teacher with visual likelihood and one-step joint-outcome likelihood."""
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

from saccade import gaze_credit as G

_ORIGINAL = G.scores


def sites(chunk, model, prefix, count, rng):
    """Retain ordinary sampling and stratify the remaining labels by the joint outcome."""
    games = chunk["episode"]
    valid = chunk["valid"][:, :-1] & chunk["valid"][:, 1:]
    valid &= (games[:, :-1] == games[:, 1:]) & (chunk["ts"][:, :-1] >= prefix)
    valid[:, :prefix] = False
    labels = np.stack(np.nonzero(valid), axis=1)
    count = min(count, len(labels))
    if count == 0:
        return labels[:0]
    low, high = np.split(rng.permutation(len(labels)), [count//2])
    lane, t = labels.T
    with torch.no_grad():
        r = torch.as_tensor(chunk["reward"][lane,t+1],device=model.outcome.bin_value.device)
        reward_bin = model.outcome.bin_of(r).cpu().numpy()
    end = chunk["terminated"][lane,t+1]
    outcomes = 2*reward_bin + end
    weight = 1./np.bincount(outcomes)[outcomes[high]]
    extra = rng.choice(high,count-len(low),replace=False,p=weight/weight.sum())
    return labels[np.r_[low,extra]]


@torch.no_grad()
def scores(model,cfg,obs,data,ri,rs,rows,t,windows,*args,**kwargs):
    # This historical adapter also runs against the current teacher, which already includes continuation.
    if getattr(G,"CREDIT_TARGETS",None) == ("joint_outcome","future_visual"):
        return _ORIGINAL(model,cfg,obs,data,ri,rs,rows,t,windows,*args,**kwargs)
    reward_logp = model.outcome.reward_logp
    actual_end = data["terminated"][rows,t+1].repeat_interleave(windows.shape[1])

    def joint_logp(hidden,reward):
        log_continue = model.outcome.cont_logit(hidden,reward).float()
        return reward_logp(hidden,reward) + F.logsigmoid(torch.where(actual_end,-log_continue,log_continue))

    with patch.object(model.outcome,"reward_logp",joint_logp):
        return _ORIGINAL(model,cfg,obs,data,ri,rs,rows,t,windows,*args,**kwargs)


class JointCredit(G.Credit):
    """Keep the existing physical, reward and visual branches, with a joint outcome score."""
    def score(self,*args,**kwargs):
        with patch.object(G,"scores",scores):
            return super().score(*args,**kwargs)
