"""New-head GPU finite gradients and interrupted/resumed optimizer/RNG equivalence."""
from model import *
import copy,gc
def run():
    settings();assert torch.cuda.is_available();results={};g=torch.Generator().manual_seed(2026101971)
    cond=(torch.randn(4,81,192,generator=g).cuda(),torch.randn(4,81,192,generator=g).cuda(),torch.randn(4,81,256,generator=g).cuda(),torch.randn(4,256,generator=g).cuda(),torch.tensor([0,1,5,6],device='cuda'))
    target=torch.randn(4,81,192,generator=g).cuda()*.5;wt=torch.tensor([1.,2.,1.,2.],device='cuda')
    def update(n,o,r,arm):
        o.zero_grad();loss=objective(n,arm,cond,target,wt,r);loss.backward();torch.nn.utils.clip_grad_norm_(n.parameters(),1,error_if_nonfinite=True);o.step();return float(loss.detach())
    for arm in ('mean','edm'):
        n=Head(1).cuda();o=torch.optim.AdamW(n.parameters(),lr=1e-4,weight_decay=.01);r=torch.Generator().manual_seed(2026101972)
        z1=update(n,o,r,arm);state=dict(head={k:v.detach().cpu().clone() for k,v in n.state_dict().items()},opt=copy.deepcopy(o.state_dict()),rng=r.get_state(),torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all())
        z2=update(n,o,r,arm);expected={k:v.detach().cpu().clone() for k,v in n.state_dict().items()};expected_rng=r.get_state();del n,o;gc.collect();torch.cuda.empty_cache()
        n=Head(1).cuda();n.load_state_dict(state['head']);o=torch.optim.AdamW(n.parameters(),lr=1e-4,weight_decay=.01);o.load_state_dict(state['opt']);r.set_state(state['rng']);torch.set_rng_state(state['torch_rng']);torch.cuda.set_rng_state_all(state['cuda_rng'])
        z3=update(n,o,r,arm);diff=max(float((v.detach().cpu()-expected[k]).abs().max()) for k,v in n.state_dict().items());assert diff<=1e-6 and torch.equal(expected_rng,r.get_state());assert np.isfinite([z1,z2,z3]).all()
        results[arm]=dict(update1=z1,update2=z2,resumed_update2=z3,parameter_maxdiff=diff,noise_rng_exact=True);del n,o;gc.collect();torch.cuda.empty_cache()
    result=dict(complete=True,arms=results,BN_modules=0,source_sha256=pins([*identities(),Path(__file__),HERE/'math.json']))
    write(HERE/'mechanics.json',result);print(json.dumps(result),flush=True)
if __name__=='__main__':run()
