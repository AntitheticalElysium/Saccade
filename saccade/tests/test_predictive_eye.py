import json
import numpy as np
import pytest
import torch

from saccade import model as M, predictive_eye as PE, train as TR
from saccade.gaze_credit import CREDIT_TARGETS
from saccade.gaze_rollout import current_tokens, physical_base
from saccade.predictive_eye import Controller


def test_predictive_eye_rejects_reward_only_checkpoint_labels():
    eye = object.__new__(Controller)
    with pytest.raises(ValueError, match="credit targets differ"):
        eye.load_state({"credit_targets": ("reward", CREDIT_TARGETS[1])})


def test_gaze_physical_tokens_match_native_current_frame():
    """The look pass is the world's own current-frame computation, spatial RoPE included (AGENT.md decision 3 item 7):
    its temporal layers rotate by the cells' location phases, which within one frame don't cancel."""
    cfg=TR.load_cfg()
    cfg["record"]={"read":"mlp","modes":2,"read_init_seed":29}
    cfg["denoiser"].update(width=32,heads=2,cond_channels=32,mlp_hidden=64,past_glimpses=True,spatial_rope=4)
    torch.manual_seed(18)
    den=M.Denoiser(cfg).eval()
    # Exercise actual attention, record reads and location phases, even at an untrained checkpoint.
    with torch.no_grad():
        for block in den.blocks:
            block.mod.weight.normal_(std=.04)
            block.mod.bias.normal_(std=.04)
        den.record_read[-1].weight.normal_(std=.02)
        loc=den.place.location
        loc.W.normal_(),loc.psi.normal_(),loc.world.copy_(torch.rand(M.N)>.3)
        p=torch.randn(2,1,M.N,den.inp[0].in_features)
        g=torch.randn(2,1,M.G,den.inp[1].in_features)
        v=torch.randn(2,1,den.inp[2].in_features)
        b=torch.randn(2,1,den.K,den.W)
        rec=torch.randn(2,1,M.N,den.record_read[0].in_features)
        code=torch.ones(2,1,dtype=torch.long)
        fix=torch.tensor([[[3,4]],[[6,3]]])
        pos=torch.tensor([[[5,-2]],[[-7,11]]])
        _,angle=den.embed((p,g,v),(b,rec),fix)
        a=angle.index_select(-2,den.phys).unsqueeze(-3)
        t=den.time_angles(torch.tensor(0.),pos).unsqueeze(-3)
        base=physical_base(den,p,v,rec,code,code)
        fast=current_tokens(den,base,b,(a.cos(),a.sin()),(t.cos(),t.sin()))
        seen=[]
        handle=den.final_norm.register_forward_hook(lambda _m,_x,y:seen.append(y[:,0,:M.N]))
        try:
            den.step((p,g,v),code,code,(b,rec),fix,den.new_cache(),pos=pos)
            den.step((p,-3*g,v),code,code,(b,rec),fix.flip(0),den.new_cache(),pos=pos)
        finally:
            handle.remove()
        torch.testing.assert_close(fast,seen[0],atol=2e-5,rtol=2e-5)
        torch.testing.assert_close(seen[0],seen[1],atol=0,rtol=0)
        assert (current_tokens(den,base,b,(a.cos(),a.sin()))-fast).abs().max()>1e-3   # the rotations are not vacuous


def test_interrupted_checkpoint_keeps_previous_complete_state(tmp_path,monkeypatch):
    latest=tmp_path/"latest.pt"
    TR.atomic_checkpoint({"update":1},latest)

    def partial_write(_state,partial):
        partial.write_bytes(b"partial")
        raise OSError("simulated interrupted save")

    monkeypatch.setattr(torch,"save",partial_write)
    with pytest.raises(OSError,match="interrupted save"):
        TR.atomic_checkpoint({"update":2},latest)
    assert torch.load(latest,weights_only=True)=={"update":1}


def test_release_serves_only_a_passing_candidate(tmp_path,monkeypatch):
    """AGENT.md decision 3 item 7: a candidate that passes against uniform and is not credibly worse than the served
    head is served (the first switches training to learned_share); a failure, a missing cohort, a candidate worse than
    the served head or an untrained eye leaves the served head and share; a served head credibly worse than uniform is
    withdrawn to uniform acquisition."""
    eye=object.__new__(Controller)
    eye.initialized,eye.version,eye.served_version=True,3,0
    eye.settings={"learned_share":.8,"release":{"outcome_margin":.01,"visual_margin":.0002}}
    eye.mixture=torch.zeros(())
    eye.candidate,eye.published=torch.nn.Linear(2,2),torch.nn.Linear(2,2)
    eye.log=tmp_path/"predictive_gaze.jsonl"
    cohorts=("visual","reward","changed_reward","continued","termination")
    readings={"served":None,"versus":None}
    monkeypatch.setattr(PE,"qualify",lambda *args:readings)
    fine=lambda:{k:{"lower":-.0001 if k=="visual" else -.009,"upper":.001} for k in cohorts}
    for visual,outcome,missing in ((-.0003,0.,None),(0.,-.02,None),(0.,0.,"termination")):
        readings["candidate"]={k:{"lower":visual if k=="visual" else outcome,"upper":.001} for k in cohorts}
        if missing:
            readings["candidate"][missing]=None
        assert eye.release(None,[],100) is False and eye.served_version==0 and float(eye.mixture)==0
    readings["candidate"]=fine()
    assert eye.release(None,[],200) is True and eye.served_version==3 and float(eye.mixture)==pytest.approx(.8)
    for a,b in zip(eye.candidate.parameters(),eye.published.parameters()):
        torch.testing.assert_close(a,b,rtol=0,atol=0)
    served={k:v.clone() for k,v in eye.published.state_dict().items()}
    eye.version=4
    torch.nn.init.zeros_(eye.candidate.weight)
    readings["candidate"]["termination"]={"lower":-.5,"upper":-.2}                # fails against uniform
    readings["served"],readings["versus"]=fine(),fine()
    assert eye.release(None,[],300) is False and eye.served_version==3 and float(eye.mixture)==pytest.approx(.8)
    readings["candidate"]=fine()                                                    # passes, but worse than served
    readings["versus"]["termination"]={"lower":-.06,"upper":-.02}
    assert eye.release(None,[],350) is False and eye.served_version==3 and float(eye.mixture)==pytest.approx(.8)
    assert all(torch.equal(v,eye.published.state_dict()[k]) for k,v in served.items())
    readings["candidate"]["visual"]={"lower":-.0009,"upper":.001}                   # inconclusive; the served head
    readings["versus"]=fine()                                                       # credibly worse than uniform
    readings["served"]["visual"]={"lower":-.002,"upper":-.0005}
    assert eye.release(None,[],375) is False and eye.served_version==0 and float(eye.mixture)==0
    status=[json.loads(x).get("status") for x in eye.log.read_text().splitlines()]
    assert status[-3:]==["worse than uniform","worse than the served head","inconclusive; served head withdrawn"]
    eye.initialized=False
    assert eye.release(None,[],400) is None
    assert len(eye.log.read_text().splitlines())==7


def test_sites_keep_half_uniform_and_stratify_the_rest_by_outcome():
    class Outcome:
        bin_value=torch.zeros(1)
        bin_of=staticmethod(lambda r:(r!=0).long())
    class Model:
        outcome=Outcome()
    n,T=4,40
    chunk={"episode":np.ones((n,T),int),"valid":np.ones((n,T),bool),"ts":np.tile(np.arange(T),(n,1)),
           "reward":np.zeros((n,T),np.float32),"terminated":np.zeros((n,T),bool)}
    chunk["reward"][0,20],chunk["terminated"][1,30]=1.,True
    picked=[PE.select_sites(chunk,Model(),8,16,np.random.default_rng(s)) for s in range(50)]
    assert all(len(q)==16 and len({tuple(x) for x in q})==16 and (q[:,1]>=8).all() for q in picked)
    taken=lambda site:np.mean([any(tuple(x)==site for x in q) for q in picked])
    assert min(taken((0,19)),taken((1,29)))>.9                           # each rare outcome's only site (uniform: 16 / 124)
