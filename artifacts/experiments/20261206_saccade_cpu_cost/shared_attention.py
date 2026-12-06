"""Check a Hydragen-style shared prefix under Saccade's actual attention shapes."""
import json

import torch
from torch.nn import functional as F

from .optim import CKPT, HERE, compare, load_world


@torch.inference_mode()
def main():
    torch.set_num_threads(3)
    torch.manual_seed(22533)
    device=torch.device("cpu")
    model,_=load_world(CKPT,device)
    den=model.denoiser
    attn=next(b.attn for b in den.blocks if b.temporal)
    lanes,heads,width,length=3,attn.H,attn.hd,len(den.phys)
    pastlen=den.window*(length+9)
    flash=torch.ops.aten._scaled_dot_product_flash_attention_for_cpu
    report={}
    for branches in (1,4,16):
        q=torch.randn(lanes,heads,branches,length,width)
        kp,vp=(torch.randn(lanes,heads,pastlen,width) for _ in range(2))
        kc,vc=(torch.randn(lanes,heads,branches,length,width) for _ in range(2))
        def ordinary():
            b=lanes*heads*branches
            prefix=lambda z:z.unsqueeze(2).expand(-1,-1,branches,-1,-1)
            k=torch.cat((prefix(kp),kc),-2).reshape(b,pastlen+length,width)
            v=torch.cat((prefix(vp),vc),-2).reshape(b,pastlen+length,width)
            return F.scaled_dot_product_attention(q.reshape(b,1,length,width),k[:,None],v[:,None]).reshape(q.shape)
        def shared():
            p,lp=flash(q.flatten(2,3),kp,vp,0.,False)
            s,ls=flash(q.reshape(-1,1,length,width),kc.reshape(-1,1,length,width),vc.reshape(-1,1,length,width),0.,False)
            lp=lp.reshape(q.shape[:-1])
            ls=ls.reshape_as(lp)
            weight=(lp-ls).sigmoid()[...,None]
            return p.reshape_as(q)*weight+s.reshape_as(q)*(1-weight)
        measured,timing=compare({"repeated_prefix":ordinary,"shared_prefix":shared},10)
        a,b=measured.values()
        torch.testing.assert_close(a,b,atol=5e-6,rtol=5e-6)
        report[str(branches)]={"shape":list(q.shape),"pastlen":pastlen,"timing":timing,"max_abs":float((a-b).abs().max())}
        print(branches,{name:round(x["median_ms"],3) for name,x in timing.items()},flush=True)
    (HERE/"shared_attention.json").write_text(json.dumps(report,indent=2)+"\n")


if __name__=="__main__":
    main()
