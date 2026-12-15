"""Independent scalar identities and known conditional-Gaussian sampler moments."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
from model import *
def run():
    torch.set_num_threads(4);g=torch.Generator().manual_seed(2026101970)
    # Equivalent EDM F-target regression; use FP64 scalar algebra independent of the neural implementation.
    sigma=torch.exp(torch.linspace(-6,6,101,dtype=torch.float64));den=(sigma.square()+.25).sqrt();cs=.25/den.square();co=sigma*.5/den
    clean=torch.randn(101,generator=g).double();x=clean+sigma*torch.randn(101,generator=g).double();f=torch.randn(101,generator=g).double()
    a=(sigma.square()+.25)/(sigma*.5).square()*(cs*x+co*f-clean).square();b=(f-(clean-cs*x)/co).square()
    err=float((a-b).abs().max());rel=float(((a-b).abs()/(1+b)).max());assert rel<1e-12
    # Exact oracle denoiser for N(mu,sd^2) with observation x+sigma*noise. No learned model enters the test.
    noise=torch.randn(50000,1,1,generator=g);mu=.3;sd=.5
    def oracle(x,s):return mu+sd**2/(sd**2+s*s)*(x-mu)
    y=sample_with(oracle,noise);ym=float(y.mean());ys=float(y.std(unbiased=False));assert abs(ym-mu)<.015 and abs(ys-sd)<.025,(ym,ys)
    net=Head(1);cond=(torch.randn(2,81,192,generator=g),torch.randn(2,81,192,generator=g),torch.randn(2,81,256,generator=g),torch.randn(2,256,generator=g),torch.tensor([0,5]))
    r=mean(net,cond);assert torch.count_nonzero(r)==0
    target=torch.randn(2,81,192,generator=g)*.5;z=objective(net,'edm',cond,target,torch.ones(2),g);z.backward()
    assert torch.isfinite(z) and all(torch.isfinite(p.grad).all() for p in net.parameters() if p.grad is not None)
    out=dict(complete=True,EDM_loss_relative_error=rel,EDM_loss_absolute_error=err,oracle_Gaussian_mean=ym,oracle_Gaussian_std=ys,
        zero_residual_mean_exact=True,head_parameters=sum(p.numel() for p in net.parameters()),finite_gradients=True,
        source_sha256=pins([Path(__file__),HERE/'model.py',HERE/'common.py',HERE/'PROTOCOL.md',HERE/'SOLVER_AMENDMENT.md']))
    write(HERE/'math.json',out);print(json.dumps(out),flush=True);assert not torch.cuda.is_initialized()
if __name__=='__main__':run()
