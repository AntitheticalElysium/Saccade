"""Final-source CPU checks for cloned diagnostic readers; no real-data fitting."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
import json,sys
import torch
from torch.nn import functional as F
from common import *
sys.path.insert(0,str(ROOT))
from d4mj.config import config_from_dict
from fit_gpu import calibrate

def run():
    torch.set_num_threads(4);torch.manual_seed(2026101815)
    checkpoint=load(CHECKPOINTS['D_parent_ref'])
    state={k.removeprefix('readout.'):v for k,v in checkpoint['world'].items() if k.startswith('readout.')}
    original={k:v.clone() for k,v in state.items()}
    config=config_from_dict(load(ROOT/'artifacts/lewm_m4_canonical/raw/bridge/step-002000.pt')['config'])
    reader=OutcomeReader(config,state)
    observation=torch.randn(4,81,192);history=torch.randn(4,81,256)
    reward,alive=reader(observation,history)
    assert reward.shape==(4,255) and alive.shape==(4,)
    (reward.square().mean()+alive.square().mean()).backward()
    assert all(torch.equal(original[k],v) for k,v in state.items())
    assert any(p.grad is not None and p.grad.abs().sum()>0 for p in reader.parameters())
    # A temperature/intercept must improve this intentionally miscalibrated toy,
    # without involving TRAIN or DEV labels from the real experiment.
    x=torch.tensor([-3.,-2.,-1.,0.,1.,2.,3.,4.]).repeat(32)
    y=torch.tensor([0.,0.,1.,0.,1.,1.,1.,1.]).repeat(32)
    w=torch.ones_like(x);before=float(F.binary_cross_entropy_with_logits(x,y))
    cal=calibrate(x,y,w);after=float(F.binary_cross_entropy_with_logits(x*cal['scale']+cal['intercept'],y))
    assert after<before
    result=dict(complete=True,source_readout_unchanged_after_backward=True,
        reader_gradients_live=True,reward_lead0_shape=list(reward.shape),
        calibration_decreases_synthetic_NLL=True,calibration_before=before,calibration_after=after,
        no_real_data_fit=True,historical_check='reader_checks.json retained; it predates the fitter import/source-pin amendment',
        source_sha256=pins([HERE/'reader_checks_cpu.py',HERE/'fit_gpu.py',HERE/'binary_metrics.py',HERE/'common.py',
            ROOT/'d4mj/agent.py',ROOT/'d4mj/config.py',CHECKPOINTS['D_parent_ref']]))
    write(OUT/'reader_checks_final.json',result);print(json.dumps(result),flush=True)

if __name__=='__main__':run()
