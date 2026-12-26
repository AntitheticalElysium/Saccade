"""Distinguish an absolute cue from a change between hypothetical cue representations."""
import numpy as np
from scipy.linalg import eigh
from scipy.special import softmax
from compare_eyes import load, estimate, D
from eye_scores import emit

def inputs(data):
    b=data['belief'].astype(float)
    z=data['plan'].astype(float)
    g=z.shape[1]
    belief=np.repeat(b[:,None],g,1)
    im=data['features'].mean(1,dtype=float)
    visible=np.repeat(im[:,None],g,1)
    all=z.reshape(len(z),g,-1)
    return dict(task=data['goal'].astype(float),prior=belief,image=visible,actions=softmax(data['logits'],axis=-1),
                avg=z.mean(2),**{f't{k+1}':z[:,:,k]for k in range(8)},all=all,
                all_and_prior=np.concatenate([all,belief],2),context=np.concatenate([all,belief,visible],2))
def ridge(x,y,z,scale):
    m=x.mean(0);div=x.std(0).clip(min=1.e-5)
    u=(x-m)/div
    v=(z-m)/div
    y0=y.mean(0);a=y-y0
    if u.shape[1]>len(u):
        vals,basis=eigh((u@u.T)/len(u))
        left=(v@u.T@basis)/len(u)
        right=basis.T@a
    else:
        vals,basis=eigh((u.T@u)/len(u))
        left=v@basis
        right=(basis.T@(u.T@a))/len(u)
    out=[]
    for reg in scale:
        out.append((left@(right/(vals[:,None].clip(min=0)+reg)))+y0)
    return np.stack(out)

def grouped(x,t,who,z):
    # No held-out probe decisions select the penalty.
    rng=np.random.default_rng(3126)
    keys,inverse=np.unique(who,axis=0,return_inverse=True)
    labels=rng.permutation(len(keys))[inverse]%4
    scales=[0.0003,.003,.03,.3,3.,30.,300.]
    cv=np.zeros((len(scales),2))
    for n in range(4):
        test=labels==n
        pred=ridge(x[~test],t[~test],x[test],scales)
        err=(pred-t[test])**2
        cv[:,0]+=err[:,:,:3].sum((1,2))
        cv[:,1]+=err[:,:,3:].sum((1,2))
    chosen=[scales[j] for j in cv.argmin(0)]
    q=ridge(x,t,z.reshape(-1,z.shape[-1]),chosen)
    return np.column_stack([q[0,:,:3],q[1,:,3:]]).reshape(*z.shape[:2],-1),chosen
def measure(pred,test):
    rgb=pred[:,:,:3]
    label=test['goal']
    cmd=test['actions'].astype(int)
    distance=np.linalg.norm(rgb-label,axis=-1)
    cross=np.linalg.norm(rgb-label[:,::-1],axis=-1)
    diff=((rgb[:,0]-rgb[:,1])*(label[:,0]-label[:,1])).sum(-1)
    decision=pred[:,:,3:]
    choice=decision.argmax(-1)
    same=choice==cmd
    got=choice==cmd[:,::-1]
    select=lambda x:np.take_along_axis(decision,x[:,:,None],axis=-1)[:,:,0]
    values=dict(color=((distance<cross)*1.+.5*(distance==cross)).mean(1),
                difference=(diff>0)*1.+.5*(diff==0),both=same.all(-1),accuracy=same.mean(1),
                switch=choice[:,0]!=choice[:,1],assigned=(same*1.-got).mean(1),
                margin=(select(cmd)-select(cmd[:,::-1])).mean(1))
    out={}
    for k,panel in enumerate(['redraw','visible','hidden']):
        sel=test['id'][:,2]==k
        scores=estimate(np.stack([x[sel]for x in values.values()]),test['id'][sel,0])
        out[panel]=dict(zip(values,scores))
    return out
def main():
    train,test=load('fit'),load('test')
    x,z=inputs(train),inputs(test)
    y=np.column_stack([train['goal'][:,0],np.eye(6)[train['actions'][:,0].astype(int)]])
    out={}
    for tag in x:
        pred,penalty=grouped(x[tag][:,0],y,train['episode'],z[tag])
        out[tag]=dict(penalty=penalty,**measure(pred,test))
        print(tag,penalty,*[round(out[tag]['redraw'][k][0],4)for k in out[tag]['redraw']],flush=True)
        emit('decoded',out)
    assert out['task']['redraw']['color'][0]>.99
    assert out['prior']['redraw']['color'][0]==.50 and out['image']['redraw']['difference'][0]==.5
if __name__=='__main__':main()
