"""Every path of canonical AP1 on real frames: does cutting it change a loss, and does every parameter get a gradient?"""
import copy, numpy as np, torch
from saccade import train as TR, model as M, data as D
cfg=TR.load_cfg(); dev=torch.device('cuda'); TR.pin_kernels()
torch.manual_seed(0)
model=M.M0(cfg).to(dev); TR.set_location(model,cfg)
g=torch.Generator(dev).manual_seed(5)
with torch.no_grad():                                   # zero-started gates and outputs opened
    for n,p in model.named_parameters():
        p.add_(torch.randn(p.shape,generator=g,device=dev)*(.02*p.std() if p.numel()>1 and p.std()>0 else .05))
sp=D.load_split(cfg); eps=sorted(sp['train'],key=lambda e:-e.T)[:40]
TR.set_reward_values(model,sp['train'][:200])
P=cfg['data']['context_prefix']; B,T=2,64
S=D.Streams(eps,B,P,0,cfg['memory']['sensor']); chunks=[S.next(T) for _ in range(4)]
def run(edit=None,grad=False,seed=1):
    st=model.denoiser.place.store(B,P+T*5,dev,blank=P); carry=model.belief.initial(B,dev); W=cfg['belief']['width'] if 'belief' in cfg and 'width' in cfg['belief'] else None
    cache=torch.zeros(B,P+1,model.belief.width if hasattr(model.belief,'width') else W,device=dev); rec=model.record.zero(B,dev)
    for i,c in enumerate(chunks):
        torch.manual_seed(seed+i); last=i==len(chunks)-1
        with torch.set_grad_enabled(grad and last):
            t,carry,cache,rec=TR.p1_losses(model,c,carry,cache,cfg,np.array([False,True]),10**6,rec,st)
        st.t+=T
    return t
base=run(); again=run()
keys=('g1','tsp','rec','reward','cont','reward_forecast','cont_forecast','movement')
print('repeat difference',max(abs(float(base[k]-again[k])) for k in keys))
import contextlib
@contextlib.contextmanager
def patch(obj,name,f):
    old=getattr(obj,name); setattr(obj,name,f(old))
    try: yield
    finally: setattr(obj,name,old)
def show(tag):
    r=run(); print(f'{tag:44s}',' '.join(f'{k}:{float(r[k]-base[k]):+.1e}' for k in keys))
den=model.denoiser
with patch(den.place,'read',lambda f:lambda *a,**k:f(*a,**k)*0): show("denoiser's memory read cut")
assoc=[m for m in model.modules() if isinstance(m,M.Association)][0]
with patch(assoc.read,'forward',lambda f:lambda x:f(x)*0): show("Mamba's memory read cut")
with patch(model.record,'scan',lambda f:lambda *a:(lambda y:(y[0]*0,y[1]))(f(*a))): show("record cut from the denoiser")
with patch(model.belief,'percept_embed',lambda f:lambda p,r:f(p,r*0)): show("record cut from Mamba")
with patch(den.place.location,'phase',lambda f:lambda pos:f(pos*0)): show("place phases cut (spatial RoPE)")
with patch(model.belief,'memory',lambda f:lambda b:f(b*0)): show("belief cut from the denoiser")

# earlier glimpses -> the coarse prediction: change only the glimpse of earlier frames, read a later frame's coarse output
grab={}
def hidden_run(kill):
    st=den.place.store(B,P+T,dev,blank=P); c=TR.tensors(chunks[0],dev); torch.manual_seed(3)
    with torch.no_grad(),torch.autocast('cuda',torch.bfloat16):
        Pc=model.perception(c['frames'],c['fixation']); gl=Pc.g.clone()
        if kill: gl[:,P+20]=0
        L=P+T
        x=(Pc.p,gl,Pc.v)
        mem=(model.belief.memory(torch.zeros(B,L,cfg['belief']['width'],device=dev)),model.record.scan(Pc.p,c['first'],model.record.zero(B,dev))[0].bfloat16())
        hid=[]; k=cfg['shortcut']['k_max']; sg=torch.full((B,L),cfg['shortcut']['context_signal'],device=dev,dtype=torch.long); lev=[(sg,torch.full_like(sg,k.bit_length()-1))]*2; g=torch.Generator(dev).manual_seed(1)
        noise=tuple(torch.randn(z.shape,device=dev,generator=g) for z in x)
        M.shortcut_loss(den,x,c['prev_action'],mem,c['fixation'],c['episode'],c['valid'],c['position'],cfg['shortcut'],torch.zeros(B,dtype=torch.bool,device=dev),False,lev,noise,None,hidden=hid)
        return hid[0].float()
u,w=hidden_run(False),hidden_run(True); d=(u-w).abs().amax(-1); N=81
print('glimpse of frame 20 changed -> coarse tokens, by frame:',[f'{f}:{float(d[:,P+f,:N].max()):.1e}' for f in (19,20,21,24,28,29)] , 'its own glimpse tokens:',f'{float(d[:,P+20,N:N+9].max()):.1e}')
# two lives in one world
import copy as C
short=sorted(sp['train'],key=lambda e:e.T)[:200]; S2=D.Streams(short,B,P,1,cfg['memory']['sensor']); old=chunks; own=[S2.next(T) for _ in range(4)]
same=C.deepcopy(own)
for c in same: c['world']=np.where(c['valid'],1,-1)
chunks=own; o=run(); chunks=same; s=run(); chunks=old
print('lives in the last chunk:',int(own[-1]['first'][:,P:].sum()),'| all lives one world minus each its own:',' '.join(f'{k}:{float(s[k]-o[k]):+.1e}' for k in keys))
r=run(grad=True); L=sum(v for v in TR.groups(r).values())+r['noise']+r['movement']; L.backward()
dead=[n for n,p in model.named_parameters() if p.requires_grad and (p.grad is None or float(p.grad.abs().max())==0)]
print('parameters',sum(p.numel() for p in model.parameters()),'tensors without gradient:',dead)
