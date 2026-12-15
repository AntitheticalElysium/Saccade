"""Run with CUDA_VISIBLE_DEVICES='' TRITON_INTERPRET=1."""
import json
import os
from pathlib import Path

import torch

from . import modulate, rotary


def main():
    if os.environ.get("TRITON_INTERPRET") != "1":
        raise RuntimeError("This test requires TRITON_INTERPRET=1")
    torch.set_num_threads(1)
    torch.manual_seed(1208)
    report = []
    for dtype in (torch.float32, torch.bfloat16):
        for b, n, h, width in ((1,5,2,8),(2,86,4,64)):
            qkv = torch.randn(b,1,n,3,h,width,dtype=dtype)
            q = qkv[:,:,:,0].transpose(-3,-2)
            angles = torch.randn(1,1,1,n,width//2)
            for x in (q, q.contiguous()):
                got = rotary.apply_rotary(x,angles.cos(),angles.sin())
                ref = rotary.reference(x,angles.cos(),angles.sin())
                torch.testing.assert_close(got,ref,atol=0,rtol=0)
                report.append(dict(operation="rotate",shape=list(x.shape),
                                   dtype=str(dtype),stride=list(x.stride()),max_error=0.))
    for b,n,d in ((1,6,128),(4,86,256)):
        x = torch.randn(b,1,n,d)
        scale,shift,gate,*_ = torch.randn(b,1,1,d*6,dtype=torch.bfloat16).chunk(6,-1)
        update = torch.randn_like(x,dtype=torch.bfloat16)
        for ref,a,y,residual in ((x*(1+scale)+shift,scale,shift,False),(x+gate*update,gate,update,True)):
            got = modulate.apply(x,a,y,residual)
            torch.testing.assert_close(got,ref,atol=0,rtol=0)
            report.append(dict(operation="residual" if residual else "modulate",shape=list(x.shape),max_error=0.))
    Path(__file__).with_name("fusion_parity.json").write_text(json.dumps(report,indent=2)+"\n")
    print(len(report),"elementwise parity checks passed")


if __name__ == "__main__":
    main()
