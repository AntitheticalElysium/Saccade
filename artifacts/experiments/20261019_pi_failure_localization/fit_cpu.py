"""Fixed TRAIN-only ridge probes; no world fitting, calibration or CUDA."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ['JAX_PLATFORMS']='cpu'
from study import *
import time
from torch.nn import functional as F

def design(current,representation,action):
    n=current.shape[0];pieces=[current.float()]
    if representation is not None:pieces.append(representation.float())
    pieces.extend([torch.eye(18).expand(n,-1,-1),F.one_hot(action.long(),17).float()[:,None].expand(-1,18,-1)])
    return torch.cat(pieces,-1).flatten(0,1).double()

def fit(x,y,weight):
    w=weight.double();mass=w.sum();mu=(x*w[:,None]).sum(0)/mass
    sd=(((x-mu).square()*w[:,None]).sum(0)/mass).sqrt().clamp_min(1e-6)
    z=(x-mu)/sd;ym=(y*w[:,None]).sum(0)/mass
    gram=z.T@(z*w[:,None]);regularization=1e-3*mass
    coef=torch.linalg.solve(gram+regularization*torch.eye(x.shape[1],dtype=torch.float64),z.T@((y-ym)*w[:,None]))
    return dict(mu=mu,sd=sd,coef=coef,target_mu=ym,lambda_value=float(regularization),weighted_mass=float(mass),inputs=x.shape[1]+1)

def predict(head,x):return ((x-head['mu'])/head['sd']@head['coef']+head['target_mu']).float()

def project(pca,x):return (x.double()-pca['mu'])@pca['basis']

def run():
    torch.set_num_threads(4);assert not torch.cuda.is_initialized();tape=load(OUTCOME/'train_tape.pt')
    ids=torch.where(tape['length']==15)[0];labels=load(POOL/'labels.pt')
    action=labels['actions'][tape['row'][ids],tape['start'][ids]+14]
    weight=tape['weight'][ids].double();split=np.asarray(tape['split'])[ids.numpy()]
    fitmask=torch.from_numpy(split=='FIT');auditmask=torch.from_numpy(split=='AUDIT')
    for a,b in (('FIT','CAL'),('FIT','AUDIT'),('CAL','AUDIT')):
        aa={tape['episode_id'][int(i)] for i in ids[torch.from_numpy(split==a)]};bb={tape['episode_id'][int(i)] for i in ids[torch.from_numpy(split==b)]};assert not aa&bb
    current=torch.from_numpy(np.array(np.load(OUTCOME/'current.npy',mmap_mode='r')[ids.numpy(),63:])).float()
    successor=torch.from_numpy(np.array(np.load(OUTCOME/'successor.npy',mmap_mode='r')[ids.numpy(),63:])).float()
    source=pins([*implementation(),Path(__file__),OUTCOME/'train_tape.pt',OUTCOME/'current.npy',OUTCOME/'successor.npy',POOL/'labels.pt'])
    stats={s:dict(draws=int((split==s).sum()),episodes=len({tape['episode_id'][int(i)] for i in ids[torch.from_numpy(split==s)]})) for s in ('FIT','CAL','AUDIT')}
    for name in NAMES:
        path=OUT/f'train_features_{name}.pt'
        if not path.exists():print(json.dumps(dict(waiting_for=str(path))),flush=True);return
        src={**source,**pins([path,OUTCOME/f'belief_{name}.npy'])};dest=OUT/f'probes_{name}.pt'
        if dest.exists():assert load(dest)['source_sha256']==src;continue
        start=time.time();extra=load(path);assert torch.equal(extra['indices'],ids)
        b=torch.from_numpy(np.array(np.load(OUTCOME/f'belief_{name}.npy',mmap_mode='r')[ids.numpy(),63:])).float()
        representation=torch.cat([b,extra['action_belief'][:,None].expand(-1,18,-1).float()],-1)
        xx=representation[fitmask].flatten(0,1).double();ww=weight[fitmask].repeat_interleave(18);mass=ww.sum();mu=(xx*ww[:,None]).sum(0)/mass
        centered=xx-mu;cov=centered.T@(centered*ww[:,None])/mass;eig,vec=torch.linalg.eigh(cov)
        pca=dict(mu=mu,basis=vec[:,-192:],retained_variance=float(eig[-192:].sum()/eig.clamp_min(0).sum()),fit_only=True)
        compressed=project(pca,representation).float();stages=dict(anchor=None,belief_pca=compressed,belief_full=representation,emitted=extra['emitted_hud'].float(),successor=successor)
        heads={};audit={}
        for stage,r in stages.items():
            x=design(current,r,action);y=successor.flatten(0,1).double();m=fitmask.repeat_interleave(18)
            head=fit(x[m],y[m],weight[fitmask].repeat_interleave(18));heads[stage]=head
            am=auditmask.repeat_interleave(18);e=(predict(head,x[am]).double()-y[am]).square().mean(-1)
            aw=weight[auditmask].repeat_interleave(18);audit[stage]=dict(weighted_token_MSE=float((e*aw).sum()/aw.sum()),inputs=head['inputs'])
            print(json.dumps(dict(stage='cpu_probe',name=name,route=stage,audit=audit[stage])),flush=True)
        save(dest,dict(complete=True,name=name,heads=heads,pca=pca,indices=ids,split_support=stats,audit=audit,source_sha256=src,seconds=time.time()-start))
        write(OUT/f'probes_{name}.json',dict(complete=True,name=name,split_support=stats,audit=audit,pca_retained_variance=pca['retained_variance'],seconds=time.time()-start,source_sha256=src))
    assert not torch.cuda.is_initialized()

if __name__=='__main__':run()
