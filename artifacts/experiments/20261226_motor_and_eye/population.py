"""Give each potential fixation access to individual provisional tokens, retaining a fixed-size scoring head."""
import numpy as np, torch,sys,json,time
from torch import nn
from torch.nn import functional as F
from unittest.mock import patch
import compare_eyes as C
from eye_scores import emit

class Attention(nn.Module):
    def __init__(self,channels):
        super().__init__()
        self.win=nn.Sequential(nn.Linear(512,64),nn.GELU())
        self.message=nn.Linear(256,128,bias=False)
        self.raw=nn.Linear(64,channels,bias=False)
        self.match=nn.Linear(64,channels,bias=False)
    def forward(self,feat,z):
        w=self.win(feat)
        k,v=self.message(z).chunk(2,-1)
        a=((w[:,None]@k.transpose(-2,-1))/8.).softmax(-1)
        return self.raw(w)[:,None]+self.match(w[:,None]*(a@v))
class Flat(C.Rank):
    def __init__(self,channels):
        super().__init__(channels)
        self.message=nn.Linear(2048,64,bias=False)
    def forward(self,feat,z):
        return super().forward(feat,z.flatten(-2))
def pack(u,arm,split,other=False):
    x=u['all'][split]
    task=u['task'][split].unsqueeze(-2)
    if split:
        if other in ('plan','swap'):x=x.flip(1)
        if other in ('task','swap'):task=task.flip(1)
    if arm=='task+intention':x=torch.cat([x,task],-2)
    return x
def fit():
    train,test=C.load('fit'),C.load('test')
    a=train['plan'][:,0].astype(float)
    b=test['plan'].astype(float)
    mu=a.mean(0);sd=a.std(0).clip(min=.001)
    norm=lambda y:F.normalize(torch.tensor(np.clip((y-mu)/sd,-8,8),dtype=torch.float32),dim=-1)*16.
    features=C.encoded(C.messages(train),C.messages(test))
    features['all']=(norm(a),norm(b))
    fmt=lambda x:torch.from_numpy(x.astype('f'))
    x=fmt(train['features']);xt=fmt(test['features'])
    imm=x.mean((0,1));isd=x.std((0,1)).clamp_min(.02)
    x,xt=(x-imm)/isd,(xt-imm)/isd
    tic=time.monotonic()
    for name,cls,arm in [('attention',Attention,'attention'),('all_with_task',Attention,'task+intention'),('flat',Flat,'flat')]:
        cases=[]
        path=C.R/('pop_'+name+'.npz')
        if path.exists():continue
        with patch.object(C,'code',pack),patch.object(C,'Rank',cls):
            for seed in [7136,7137,7138]:
                obj=C.learn(fmt(train['target'][:,0]),features,arm,x,xt,seed,24)
                act=C.learn(fmt(train['score'][:,0,:,None]),features,arm,x,xt,seed+500,24)
                px=C.learn(fmt(train['cover'][:,0,:,None]),features,arm,x,xt,seed+900,24)
                cases.append({tag:np.concatenate([obj[tag],act[tag],px[tag]],-1) for tag in obj})
                print(name,seed,round(time.monotonic()-tic,1),flush=True)
        np.savez_compressed(path,**{k:np.stack([d[k]for d in cases])for k in cases[0]})
def analyze():
    test=C.load('test')
    fits={name:dict(np.load(C.R/('pop_'+name+'.npz')))for name in ['attention','all_with_task','flat']}
    raw=dict(np.load(C.R/'ranking.npz'))
    for name in ['image','task']:
        fits[name]={k:raw[name+'_'+k]for k in ['right','swap']}
    out=C.analyze(test,fits)
    emit('population',out)
    for panel in ['redraw','visible','hidden']:
        for name,data in out['command'][panel]['arms'].items():
            print(panel,name,*(np.round(data[k]['allocation_command'],5) for k in ['v','swap','versus_task']))
if __name__=='__main__':
    torch.set_num_threads(1)
    assert sum(p.numel()for p in Attention(1).parameters())==sum(p.numel()for p in C.Rank(1).parameters())
    if sys.argv[1]=='fit':fit()
    else:analyze()
