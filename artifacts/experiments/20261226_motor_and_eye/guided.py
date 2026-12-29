"""Run the fitted eye messages in an actual feedback loop. See GUIDED.md."""
from context import torch, np, M, TR, HERE, F, frozen
from saccade import gaze_rollout as GR
from unittest.mock import patch
from measurements import reference_rekeys
from compare_eyes import Rank
from types import SimpleNamespace
import routes
from online import Agent
import json,sys,time

class View:
    def __init__(self,mode,rep,device):
        self.mode=mode
        if mode=='uniform':return
        data=torch.load(HERE/'run'/'learned'/f'{mode}_{rep}.pt',weights_only=True,map_location=device)
        assert data['seed']==7136+rep and data['arm']==mode
        self.obj=Rank(2).to(device)
        self.act=Rank(1).to(device)
        self.obj.load_state_dict(data['objective'])
        self.act.load_state_dict(data['motor'])
        self.obj.eval().requires_grad_(False)
        self.act.eval().requires_grad_(False)
        self.norms=data['norms']
        self.mu,self.scale=data['scale']

    def score(self,feat,task,prior,plan):
        with torch.autocast('cuda',enabled=False):
            codes=dict(image=torch.ones_like(task[:,:1]),task=task,belief=prior.half().float(),intention=plan.half().float())
            def encode(name):
                m,s,basis=self.norms[name]
                z=((codes[name].float()-m)/s).clamp(-8,8)
                return F.normalize(z@basis,dim=-1)*16.
            arms=self.mode.split('+')
            if len(arms)==1:arms*=2
            z=torch.cat([encode(a)for a in arms],1)
            x=(feat.half().float()-self.mu)/self.scale
            y=self.obj(x,z[:,None])[:,0].sum(-1)
            a=self.act(x,z[:,None])[:,0,:,0]
            return (y+.5*a)/1.25

class Searching(Agent):
    def __init__(self,*args,mode,rep,**kw):
        super().__init__(*args,**kw)
        self.selection=View(mode,rep,self.device)
        self.uniform=torch.rand(self.fixations.shape,device=self.device,generator=self.gaze)
        self.windows=M.WINDOWS.to(self.device)
        den=self.model.denoiser
        i=torch.arange(M.N,device=self.device)
        phase=torch.cat([(i%9)[:,None]*den.f_space,(i//9)[:,None]*den.f_space],-1)
        ang=torch.cat([phase,phase.new_zeros(1+den.K,phase.shape[-1])])[None,None,None]
        self.rotary=ang.cos(),ang.sin()

    def choose(self,first,c,p,v,source,mem):
        # Neither the raw image nor the future command or reward is accessible via this packet.
        assert set(c)=={'prev_action','position','felt','first'}
        u=self.uniform[self.clock]
        if self.selection.mode=='uniform' or self.clock==0:
            return torch.floor(49*u).long()
        den=self.model.denoiser
        code=torch.full_like(self.last,M.shortcut_code(7,3,8))
        base=GR.physical_base(den,source[0],source[2],mem[1],code,c['prev_action'])
        ang=den.time_angles(torch.zeros((),device=self.device),c['position']).unsqueeze(-3)
        tok=GR.current_tokens(den,base,mem[0],self.rotary,(ang.cos(),ang.sin()))
        feat=GR.take_windows(tok,self.windows)
        score=self.selection.score(feat,c['felt'][:,0,-3:],self.pred[:,0],first[:,0,0])
        p=(score/.125).softmax(-1)
        return torch.searchsorted(p.double().cumsum(-1),u.double()[:,None]).clamp_max(48)[:,0]

    def step(self,c,**kwargs):
        return super().step(c,selector=self.choose,**kwargs)
def verify():
    from compare_eyes import load
    q=load('test')
    ref=np.load(HERE/'run'/'ranking.npz')
    errors={}
    for arm in ['image','task','task+belief','task+intention']:
        for j in range(3):
            chk=View(arm,j,'cpu')
            errors[arm+str(j)]=[]
            for k in range(2):
                inp=[q['features'],q['goal'][:,k],q['belief'],q['plan'][:,k,0]]
                tape=chk.score(*(torch.as_tensor(z.astype('f')) for z in inp))
                c=ref[arm+'_right'][j,:,k,:,:3]
                expected=(c[:,:,:2].sum(-1)+.5*c[:,:,2])/1.25
                err=float(np.max(abs(expected-tape.numpy())))
                assert err<.0001,(err,arm,j,k)
                errors[arm+str(j)].append(err)
    print(max(max(x) for x in errors.values()))
    (HERE/'guide_checks.json').write_text(json.dumps(errors,indent=2)+'\n')

@torch.no_grad()
def run(smoke):
    dev=torch.device('cuda')
    TR.pin_kernels()
    torch.cuda.set_per_process_memory_fraction(.835)
    torch.manual_seed(15517)
    m,cfg,ck=frozen(dev)
    opts=SimpleNamespace(size=15,samples=8192,noise=0,steps=80 if smoke else 1000,rolling=True,workers=4,sample=False,verify=True)
    out=HERE/'run'/('guide_smoke' if smoke else 'guided')
    out.mkdir(exist_ok=True)
    modes=['uniform','image','task','task+belief','task+intention'] if not smoke else ['task+intention']
    origin=39270001 if smoke else 38270001
    with patch.object(M.PlaceStore,'rekey',reference_rekeys(M.PlaceStore.rekey)),torch.autocast('cuda',torch.bfloat16):
        for rep in range(1 if smoke else 3):
            seeds=origin+8*rep+np.arange(8)
            for arm in modes:
                file=out/f'{arm}_{rep}.npz'
                if file.exists():continue
                def make(*a,**kw):
                    return Searching(*a,mode=arm,rep=rep,**kw)
                with patch.object(routes,'Agent',make):
                    y=routes.session(m,cfg,ck,opts,'pilot','parallel',dev,seeds)
                print(arm,rep,flush=True)
                with file.with_suffix('.part').open('wb')as h:np.savez_compressed(h,**y)
                file.with_suffix('.part').replace(file)

if __name__=='__main__':
    if sys.argv[1]=='verify':verify()
    else:
        assert sys.argv[1]in ('simulate','smoke')
        run(sys.argv[1]=='smoke')
