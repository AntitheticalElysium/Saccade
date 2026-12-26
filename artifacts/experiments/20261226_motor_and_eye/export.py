"""Recreate fitted gaze probes for causal execution. Require their original scores."""
import numpy as np, torch, time, json
from compare_eyes import load,messages,encoded,learn,Rank,D,R
import compare_eyes as C
from unittest.mock import patch

SOURCES=['image','task','task+belief','task+intention']

def export():
    torch.set_num_threads(1)
    train,test=load('fit'),load('test')
    fmt=lambda x:torch.from_numpy(x.astype('f'))
    norms={}
    for j,(key,raw) in enumerate(messages(train).items()):
        a=raw[:,0].astype(float)
        n=a.shape[1]
        basis=np.linalg.qr(np.random.default_rng(313+j).standard_normal((256,n)))[0].T if n<256 else np.eye(256)
        norms[key]=tuple(fmt(z) for z in [a.mean(0),a.std(0).clip(min=.001),basis])
    source=encoded(messages(train),messages(test))
    x,xt=fmt(train['features']),fmt(test['features'])
    m=x.mean((0,1));sd=x.std((0,1)).clamp_min(.02)
    x,xt=(x-m)/sd,(xt-m)/sd
    reference=dict(np.load(R/'ranking.npz'))
    destination=R/'learned'
    destination.mkdir(exist_ok=True)
    tick=time.monotonic()
    info={}
    for arm in SOURCES:
        expected=reference[arm+'_right']
        for j,seed in enumerate([7136,7137,7138]):
            weights=[]
            class Save(Rank):
                def eval(self):
                    weights.append(self.state_dict())
                    return super().eval()
            with patch.object(C,'Rank',Save):
                obj=learn(fmt(train['target'][:,0]),source,arm,x,xt,seed,24)
                act=learn(fmt(train['score'][:,0,:,None]),source,arm,x,xt,seed+500,24)
            pred=np.concatenate([obj['right'],act['right']],-1)
            error=float(abs(pred-expected[j,:,:,:,:3]).max())
            assert error==0 and len(weights)==2,(arm,seed,error)
            print(arm,j,round(time.monotonic()-tick,1),error,flush=True)
            info[arm+str(j)]=error
            torch.save(dict(arm=arm,seed=seed,objective=weights[0],motor=weights[1],scale=(m,sd),norms=norms),destination/f'{arm}_{j}.pt')
    (D/'export.json').write_text(json.dumps(info,indent=1)+'\n')
if __name__=='__main__':export()
