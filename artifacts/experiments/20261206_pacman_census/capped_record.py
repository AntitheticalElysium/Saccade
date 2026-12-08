"""Parity check of a bounded write reusing the diffusion draw, including overlap carry."""
import json
from pathlib import Path

import torch

from saccade.model import Record

HERE=Path(__file__).resolve().parent
CKPT=HERE.parent/"20261206_ap1_pacman_v3/run/world/ckpt_10.pt"


def bounded_write(clean,noisy,signal,bound):
    original=(1-signal)[...,None,None]
    fraction=(bound/original.clamp_min(torch.finfo(clean.dtype).eps)).clamp_max(1)
    return clean+fraction*(noisy-clean)


@torch.inference_mode()
def main():
    cfg=torch.load(CKPT,weights_only=False,map_location="cpu",mmap=True)["cfg"]
    record=Record(cfg)
    gen=torch.Generator().manual_seed(22695)
    clean=torch.randn((2,57,81,record.channels),generator=gen)
    eps=torch.randn(clean.shape,generator=gen)
    s=torch.randint(0,9,clean.shape[:2],generator=gen).float()/8
    residual=1-s[...,None,None]
    noisy=(1-residual)*clean+residual*eps
    original=noisy.clone()
    cap=1/16
    fresh=bounded_write(clean,noisy,s,cap)
    expected=clean+residual.clamp_max(cap)*(eps-clean)
    torch.testing.assert_close(fresh,expected,atol=5e-7,rtol=1e-6)
    assert torch.equal(noisy,original)
    first=torch.zeros(clean.shape[:2],dtype=torch.bool)
    first[:,0]=True
    first[1,22]=True
    a,b=record.scan(fresh,first,record.zero(2))
    prefix=8
    begin,end=0,29
    initial=record.zero(2)
    before,after=record.scan(fresh[:,begin:end],first[:,begin:end],initial)
    overlap=fresh[:,end-prefix:end].clone()
    recovered=torch.cat((overlap, bounded_write(clean[:,end:],noisy[:,end:],s[:,end:],cap)),1)
    ai,bi=record.scan(recovered,first[:,end-prefix:],after[:,end-prefix-1])
    assert torch.equal(a[:,end-prefix:],ai) and torch.equal(b[:,end-prefix:],bi)
    out={"cap":cap,"max_absolute_error":float((fresh-expected).abs().max()),"carried_prefix_bitwise":True,
         "attention_input_unchanged":True,
         "prefix_storage_bytes_16_lanes":16*prefix*81*record.channels*4}
    (HERE/"cap_parity.json").write_text(json.dumps(out,indent=2)+"\n")
    print(out,flush=True)


if __name__=="__main__":
    main()
