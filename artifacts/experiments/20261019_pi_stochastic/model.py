"""Joint residual denoising or conditional mean; all old world weights stay frozen."""
from common import *
from torch import nn
from torch.nn import functional as F

class Block(nn.Module):
    def __init__(self):
        super().__init__();self.n1=nn.LayerNorm(256);self.attn=nn.MultiheadAttention(256,4,batch_first=True,dropout=0)
        self.ff=nn.Sequential(nn.LayerNorm(256),nn.Linear(256,512),nn.GELU(),nn.Linear(512,256))
    def forward(self,x):
        z=self.n1(x);x=x+self.attn(z,z,z,need_weights=False)[0];return x+self.ff(x)

class Head(nn.Module):
    def __init__(self,seed):
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(2026101960+seed);self.input=nn.Linear(192+192+256+256+17+192+64,256)
            self.pos=nn.Parameter(torch.zeros(81,256));nn.init.trunc_normal_(self.pos,std=.02)
            self.blocks=nn.Sequential(*[Block() for _ in range(3)]);self.out=nn.Sequential(nn.LayerNorm(256),nn.Linear(256,192))
            nn.init.zeros_(self.out[-1].weight);nn.init.zeros_(self.out[-1].bias)
    def forward(self,current,after,belief,ha,action,noisy,cnoise):
        freq=torch.exp(-np.log(10000)*torch.arange(32,device=noisy.device).float()/31)
        if cnoise is None:t=noisy.new_zeros(len(noisy),81,64)
        else:
            angle=cnoise[:,None]*freq[None];t=torch.cat([angle.sin(),angle.cos()],-1)[:,None].expand(-1,81,-1)
        x=torch.cat([current,after,belief,ha[:,None].expand(-1,81,-1),F.one_hot(action.long(),17).float()[:,None].expand(-1,81,-1),noisy,t],-1)
        return self.out(self.blocks(self.input(x)+self.pos)).float()

def denoise(net,x,sigma,conditions):
    sig=torch.as_tensor(sigma,device=x.device,dtype=torch.float32).expand(len(x));s=sig[:,None,None]
    denom=(s.square()+.25).sqrt();skip=.25/denom.square();out=s*.5/denom
    return skip*x.float()+out*net(*conditions,x.float()/denom,sig.log()/4)

def mean(net,conditions):
    current=conditions[0];return net(*conditions,torch.zeros_like(current),None)

def sample_with(denoiser,noise,steps=32):
    # Algorithm2, EDM: zero churn, Heun integration, FP64 state / FP32 denoising.
    tt=(80**(1/7)+torch.arange(steps,device=noise.device,dtype=torch.float64)/(steps-1)*(.002**(1/7)-80**(1/7)))**7
    tt=torch.cat([tt,torch.zeros_like(tt[:1])]);x=noise.double()*tt[0]
    for i,(s,t) in enumerate(zip(tt[:-1],tt[1:])):
        old=x;d=(x-denoiser(x.float(),s.float()).double())/s;x=old+(t-s)*d
        if i<steps-1:
            d2=(x-denoiser(x.float(),t.float()).double())/t;x=old+(t-s)*(d+d2)/2
    return x.float()

def sample(net,conditions,noise):return sample_with(lambda x,s:denoise(net,x,s,conditions),noise)

def objective(net,arm,conditions,target,weight,g):
    if arm=='mean':prediction=mean(net,conditions);error=(prediction-target).square().flatten(1).mean(-1)
    else:
        sigma=(torch.randn(len(target),generator=g)*1.2-1.2).exp().to(target.device);eps=torch.randn(target.shape,generator=g).to(target.device)
        prediction=denoise(net,target+sigma[:,None,None]*eps,sigma,conditions)
        error=((sigma.square()+.25)/(sigma*.5).square())*(prediction-target).square().flatten(1).mean(-1)
    return (error*weight).sum()/weight.sum()
