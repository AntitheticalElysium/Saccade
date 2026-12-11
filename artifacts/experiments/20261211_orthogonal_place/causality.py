"""A future observation cannot change the learned binding or read for the past."""
import json
import torch
from saccade import model as M,train as T
from .bank import install
from .train_arm import OUT,HIST,load

def main():
    torch.set_num_threads(2);torch.manual_seed(92761)
    world=M.M0(T.load_cfg());world.load_state_dict(load(HIST/'native/weights.pt')['model'])
    mem=install(world.denoiser.place,'mub_min',16)
    length=89;prefix=8;cut=63
    t=torch.arange(length)[None]-prefix;uid=(t>=0).long();valid=t>=0
    k=t.clamp_min(0)%25;pos=torch.stack((k%5,k//5),-1)
    fix=torch.randint(1,8,(1,length,2));hidden=torch.randn(1,length,M.NT,256).requires_grad_()
    def evaluate(h,p,f):
        run=mem.run(mem.empty(1,prefix,'cpu'),p,t,f,uid,valid,prefix)
        for store in range(len(mem.stores)):v=mem.chunk(store,h,run)
        return v
    y=evaluate(hidden,pos,fix)
    gradient=torch.autograd.grad(y[:,:cut].square().sum(),hidden)[0]
    assert gradient[:,:cut].norm()>0
    suffix_gradient=gradient[:,cut:].abs().max().item()
    altered=hidden.detach().clone();altpos=pos.clone();altfix=fix.clone()
    altered[:,cut:]=100*torch.randn_like(altered[:,cut:]);altpos[:,cut:]=torch.randint(-2,4,altpos[:,cut:].shape);altfix[:,cut:]=4
    with torch.no_grad(): z=evaluate(altered,altpos,altfix)
    prior_abs=(y[:,:cut]-z[:,:cut]).abs().max().item()
    suffix_abs=(y[:,cut:]-z[:,cut:]).abs().max().item()
    assert prior_abs<2e-5 and suffix_gradient==0 and suffix_abs>.1
    o={'prefix_max_abs':prior_abs,'gradient_to_future':suffix_gradient,'suffix_max_abs':suffix_abs,'width':16,'unique_prefix_addresses':25}
    (OUT/'causality.json').write_text(json.dumps(o,indent=2)+'\n');print(o)
if __name__=='__main__':main()
