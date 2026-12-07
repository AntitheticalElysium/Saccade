import pytest
import torch

from saccade import model as M, train as TR
from saccade.gaze_credit import CREDIT_TARGETS
from saccade.gaze_rollout import current_tokens, physical_base
from saccade.predictive_eye import Controller


def test_predictive_eye_rejects_reward_only_checkpoint_labels():
    eye = object.__new__(Controller)
    with pytest.raises(ValueError, match="credit targets differ"):
        eye.load_state({"credit_targets": ("reward", CREDIT_TARGETS[1])})


def test_gaze_physical_tokens_match_native_current_frame():
    cfg=TR.load_cfg()
    cfg.pop("memory",None)
    cfg["record"]={"read":"mlp","modes":2,"read_init_seed":29}
    cfg["denoiser"].update(width=32,heads=2,cond_channels=32,mlp_hidden=64,past_glimpses=True)
    torch.manual_seed(18)
    den=M.Denoiser(cfg).eval()
    # Exercise actual attention and record reads, even at an untrained checkpoint.
    with torch.no_grad():
        for block in den.blocks:
            block.mod.weight.normal_(std=.04)
            block.mod.bias.normal_(std=.04)
        den.record_read[-1].weight.normal_(std=.02)
        p=torch.randn(2,1,M.N,den.inp[0].in_features)
        g=torch.randn(2,1,M.G,den.inp[1].in_features)
        v=torch.randn(2,1,den.inp[2].in_features)
        b=torch.randn(2,1,den.K,den.W)
        rec=torch.randn(2,1,M.N,den.record_read[0].in_features)
        code=torch.ones(2,1,dtype=torch.long)
        fix=torch.tensor([[[3,4]],[[6,3]]])
        _,angle=den.embed((p,g,v),(b,rec),fix)
        a=angle.index_select(-2,den.phys).unsqueeze(-3)
        fast=current_tokens(den,physical_base(den,p,v,rec,code,code),b,(a.cos(),a.sin()))
        seen=[]
        handle=den.final_norm.register_forward_hook(lambda _m,_x,y:seen.append(y[:,0,:M.N]))
        try:
            den.step((p,g,v),code,code,(b,rec),fix,den.new_cache())
            den.step((p,-3*g,v),code,code,(b,rec),fix.flip(0),den.new_cache())
        finally:
            handle.remove()
        torch.testing.assert_close(fast,seen[0],atol=2e-5,rtol=2e-5)
        torch.testing.assert_close(seen[0],seen[1],atol=0,rtol=0)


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


def test_publish_rejects_stale_or_failed_heldout_evidence():
    eye=object.__new__(Controller)
    eye.initialized=True
    eye.version=3
    eye.settings={"release_after_frames":100,"rare_loss_margin":0.0}
    eye.last_validation_frame=-1
    eye.rung=0
    eye.mixture=torch.zeros(())
    eye.candidate=torch.nn.Linear(2,2)
    eye.published=torch.nn.Linear(2,2)
    eye.buffer=None
    assert not eye.publish(version=2,frames=120,visual_lower=.01,rare_reward_lower=.01)
    assert not eye.publish(version=3,frames=99,visual_lower=.01,rare_reward_lower=.01)
    assert not eye.publish(version=3,frames=120,visual_lower=.01,rare_reward_lower=-.01)
    assert not eye.publish(version=3,frames=120,visual_lower=.01,rare_reward_lower=.01)
    assert eye.rung==0 and eye.mixture==0
    assert eye.publish(version=3,frames=121,visual_lower=.01,rare_reward_lower=.01)
    assert eye.rung==1 and eye.served_version==3 and eye.mixture==.2
    for a,b in zip(eye.candidate.parameters(),eye.published.parameters()):
        torch.testing.assert_close(a,b,rtol=0,atol=0)
