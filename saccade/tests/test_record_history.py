import torch

from saccade.model import N, Record
from saccade.record_history import age_record, older_reads


def test_older_record_keeps_exact_age_and_stops_at_reset():
    cfg={"record":{"modes":4,"fovea_modes":2,"dt":.03125},
         "perception":{"periphery":{"token_dim":3},"fovea":{"token_dim":2}}}
    record=Record(cfg)
    torch.manual_seed(122807)
    src=torch.randn(2,12,N,record.channels+record.fovea)
    reset=torch.zeros(2,12,dtype=torch.bool)
    reset[:,0]=True
    reset[1,6]=True
    episode=reset.long().cumsum(1)
    valid=torch.ones_like(reset)
    all_reads,_=record.scan(src,reset,record.zero(2))
    delay=4
    actual=older_reads(record,all_reads,episode,valid,delay)
    for t in range(src.shape[1]):
        masked=src[:,:t+1].clone()
        masked[:,max(0,t-delay):]=0
        expected=record.scan(masked,reset[:,:t+1],record.zero(2))[0][:,-1]
        torch.testing.assert_close(actual[:,t],expected,atol=2e-7,rtol=3e-6)
    torch.testing.assert_close(age_record(record,all_reads,0),all_reads,atol=0,rtol=0)
