"""Loss components for the proposed real-model studies; no fitting entry point.

Reference/history-blind predictions and metric calibration must be out-of-episode TRAIN
estimates. Neither semantic event labels nor simulator state enter these losses.
This is an implementation of objective components, not a validated training recipe.
"""
import itertools
import torch
from torch import Tensor


def error_second_moment(prediction: Tensor, target: Tensor) -> Tensor:
    """[N,G,D] -> [G,D,D]; proper conditional-mean prediction risk by direction."""
    error=prediction.float()-target.float()
    return torch.einsum('ngd,nge->gde',error,error)/len(error)


@torch.no_grad()
def predictive_skill_whitener(history_blind_risk: Tensor, reference_risk: Tensor,
                              eigenvalue_uncertainty: Tensor):
    """Whiten reference's predictable improvement, not Raw feature variance.

    Uncertainty is measured by TRAIN episode resampling/cross-fitting, not chosen
    on evaluation data. Unsupported directions are returned explicitly; their
    removal MUST NOT be reported as an importance or information-absence finding.
    """
    # A copy baseline would exempt facts that copying already preserves. That is
    # wrong for a retention objective. This baseline may see query/action only.
    skill=history_blind_risk.float()-reference_risk.float()
    skill=.5*(skill+skill.transpose(-1,-2))
    eigenvalues,vectors=torch.linalg.eigh(skill)
    uncertainty=eigenvalue_uncertainty.float()
    if uncertainty.ndim==1:uncertainty=uncertainty[:,None]
    supported=eigenvalues>uncertainty
    scale=torch.where(supported,eigenvalues.clamp_min(1e-12).rsqrt(),torch.zeros_like(eigenvalues))
    whiten=vectors*scale.unsqueeze(-2)
    return whiten,supported,eigenvalues


@torch.no_grad()
def choose_regret_direction(student_risk: Tensor, reference_risk: Tensor,
                            whiten: Tensor, supported: Tensor):
    """TRAIN running risks -> most deficient query/direction, stopped for SGD.

    [G,D,D] risks, with supported eigenspaces from predictive_skill_whitener.
    Selecting on a minibatch is noisy; the protocol specifies running TRAIN
    estimates. This does not guarantee convergence of the minimax optimization.
    """
    gap=student_risk.float()-reference_risk.float()
    matrix=whiten.transpose(-1,-2)@gap@whiten
    matrix=.5*(matrix+matrix.transpose(-1,-2))
    valid_group=supported.any(-1)
    if not bool(valid_group.any()):raise ValueError('No reference-qualified predictive directions')
    # Unsupported zero eigenspaces must not beat genuinely negative regret.
    # Project to each supported eigenspace before solving its eigenproblem.
    best=[]
    for group in range(len(matrix)):
        idx=supported[group].nonzero()[:,0]
        if not len(idx):continue
        sub=matrix[group][idx[:,None],idx[None,:]]
        eig,vec=torch.linalg.eigh(sub)
        coordinate=torch.zeros(matrix.shape[-1],device=matrix.device)
        coordinate[idx]=vec[:,-1]
        direction=whiten[group]@coordinate
        best.append((float(eig[-1]),group,direction))
    value,group,direction=max(best,key=lambda x:x[0])
    return group,direction,value


def directional_predictive_regret(prediction: Tensor, reference_prediction: Tensor,
                                  target: Tensor, group: int, direction: Tensor):
    """A factual future-test score, NOT regression to the teacher's predictions.

    prediction/reference/target: [N,G,D]. The reference subtracts a fixed risk
    floor; it is not the target. The whitener normalizes direction by recoverable
    skill, so a further denominator is unnecessary. A student can beat reference.
    """
    v=direction.detach()
    err=(prediction[:,group].float()-target[:,group].detach().float())@v
    ref=(reference_prediction[:,group].detach().float()-target[:,group].detach().float())@v
    return err.square().mean()-ref.square().mean()


def two_sample_profile_risk(samples: Tensor, target: Tensor) -> Tensor:
    """[2,N,G,D], [N,G,D] -> [G,D,D], unbiased risk of the model's mean profile.

    Two independent model samples, conditional on identical observed history and
    intervention, are essential. For a path test these must be independent full
    model trajectories. Averaging samples then taking squared error adds a
    variance penalty and can falsely reward deterministic conditional means.
    The finite-sample matrix need not be positive semidefinite; its expectation
    is the squared conditional-mean error plus target conditional covariance.
    No sample is averaged into the concrete state fed back during imagination.
    """
    if samples.shape[0]!=2 or samples.shape[1:]!=target.shape:
        raise ValueError('Two matched, conditionally independent model samples required')
    e1=samples[0].float()-target.detach().float()
    e2=samples[1].float()-target.detach().float()
    cross=torch.einsum('ngd,nge->gde',e1,e2)/len(target)
    return .5*(cross+cross.transpose(-1,-2))


def conditional_gaussian_rate(mean: Tensor, log_std: Tensor,
                              prior_mean: Tensor, prior_log_std: Tensor):
    """Optional sequential VIB rate upper bound, summed over the code dimensions.

    The prior may use only previous belief/action, not the current observation.
    Actual nonzero-noise samples must feed the recurrent network for this to be
    an information bottleneck. Applied to deterministic means alone it is not.
    Not used to claim that current hidden-state width is a measured bitrate.
    """
    mean,log_std,prior_mean,prior_log_std=(x.float() for x in (mean,log_std,prior_mean,prior_log_std))
    kl=prior_log_std-log_std+.5*(torch.exp(2*(log_std-prior_log_std))+
        (mean-prior_mean).square()*torch.exp(-2*prior_log_std)-1)
    return kl.sum(-1).mean()


@torch.no_grad()
def joint_history_bisimulation_target(next_i: Tensor,next_j: Tensor,
                                     reward_i: Tensor,reward_j: Tensor,
                                     continue_i: Tensor,continue_j: Tensor,
                                     discount: float=.99,termination_cost: float=1.):
    """All-action empirical OT of JOINT (reward,continuation,next belief) laws.

    next_i/j [N,A,K,D], others [N,A,K]. Equal K<=6 -> exact uniform OT by
    permutations. This target is an estimator from a learned HISTORY-conditional
    law. A simulator's K forks at one privileged hidden snapshot are NOT generally
    K samples from the agent's posterior belief law. Do not substitute silently.
    next belief and metric must be from a stopped target network.
    """
    _,_,k,_=next_i.shape
    if next_j.shape!=next_i.shape or k>6:raise ValueError('Matched small joint samples required')
    cost=(reward_i[..., :,None]-reward_j[...,None,:]).abs()
    cost=cost+termination_cost*(continue_i[..., :,None]-continue_j[...,None,:]).abs()
    # Terminated successors map to one fixed absorbing code. Multiplying pair
    # distances by c_i*c_j instead can violate the triangle inequality.
    absorbing_i=continue_i[...,None]*next_i
    absorbing_j=continue_j[...,None]*next_j
    latent=(absorbing_i[..., :,None,:]-absorbing_j[...,None,:,:]).abs().mean(-1)
    cost=cost+discount*latent
    idx=torch.arange(k,device=cost.device)
    assignments=torch.stack([cost[...,idx,torch.tensor(p,device=cost.device)].mean(-1)
                              for p in itertools.permutations(range(k))],-1)
    return assignments.min(-1).values.max(-1).values


def history_bisimulation_loss(belief_i: Tensor,belief_j: Tensor,target: Tensor):
    distance=(belief_i.float()-belief_j.float()).abs().mean(-1)
    return (distance-target.detach()).square().mean()
