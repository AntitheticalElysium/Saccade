"""Frozen F6 diagnostics on matched 128 DEV episodes, CPU labels only for diagnostic strata and oracle shift."""
import importlib,json
from pathlib import Path
import numpy as np
import torch
from saccade import data as D, model as M, train as TR
from saccade.eval import s1 as S
torch.set_num_threads(2)
dev=S.DEV
ROOT=TR.ROOT/'artifacts/experiments'
DOSE=importlib.import_module('artifacts.experiments.20261114_f6_dissection.dose')
L=dict(np.load(S.LABELS/'s0_dev_labels.npz'))
ids=np.sort(np.random.default_rng(8146).choice(len(L['ep_T']),128,replace=False))
so=np.r_[0,np.cumsum(L['ep_T']+1)]; ao=np.r_[0,np.cumsum(L['ep_T'])]
Ls={}
for k,x in L.items():
 if k.startswith('ep_'):
  Ls[k]=x[ids]
 else:
  off=so if k.startswith('s_') else ao
  Ls[k]=np.concatenate([x[off[i]:off[i+1]] for i in ids])
offs=np.r_[0,np.cumsum(Ls['ep_T']+1)]
rr,cc=torch.meshgrid(torch.arange(7,device=dev),torch.arange(9,device=dev),indexing='ij')
rr,cc=rr.flatten(),cc.flatten()
@torch.no_grad()
def oracle():
 _,m,cfg,_=DOSE.load(10)
 rows=[]
 for e,z in enumerate(S.encode(m,Ls,cfg)):
  lo,hi=offs[e:e+2]
  d=torch.as_tensor(np.diff(Ls['s_pos'][lo:hi].astype('int32'),axis=0),device=dev)
  moved=(d!=0).any(1)&~torch.as_tensor(Ls['s_sleep'][lo:hi-1],device=dev)
  p=z['p'].to(dev).float()
  a,b=p[:-1,:63],p[1:,:63]
  dr=rr[None]+d[:,0,None];dc=cc[None]+d[:,1,None]
  ok=(dr>=0)&(dr<7)&(dc>=0)&(dc<9)&moved[:,None]
  shifted=a.gather(1,(dr.clamp(0,6)*9+dc.clamp(0,8))[...,None].expand(-1,-1,a.shape[-1]))
  pred=a+m.token_forecast(z['bp'][1:].to(dev).float())[:,:63]
  p0=(a-b).square().mean(-1)
  h=(pred-b).square().mean(-1)
  o=(shifted-b).square().mean(-1)
  rows.append([int(moved.sum()),int(ok.sum()),float(p0[ok].sum()),float(h[ok].sum()),float(o[ok].sum()),float(h[moved].sum()),int(len(d))])
 t=np.sum(rows,0)
 return {"episodes":len(rows),"frames":int(t[6]),"moved":int(t[0]),"overlap_cells":int(t[1]),
         "copy_mse_overlap":t[2]/t[1],"head_mse_overlap":t[3]/t[1],"oracle_shift_mse_overlap":t[4]/t[1],
         "fraction_moved_map_head_error_in_overlap":t[3]/t[5]}
def gradients(k):
 ck,m,cfg,params=DOSE.load(k)
 saved=torch.load(ck,map_location='cpu',weights_only=False,mmap=True)
 d=cfg['data'];P=d['context_prefix'];S_=d['chunk_steps'][int(k>=5)]
 episodes=D.load_split(cfg)['train'];offset=D.frame_offsets(episodes)
 st=D.Streams(episodes,d['streams'],P,seed=DOSE.F6.WORLD_SEED,targets_offsets=offset)
 st.load_state(saved['streams'])
 chunk=st.next(S_)
 pos=Ltrain['s_pos'].astype(int);body=Ltrain['s_body'].astype(int);sleep=Ltrain['s_sleep']
 keys={(s,t):i for i,(s,t) in enumerate(zip(Ltrain['ep_shard'],Ltrain['ep_slot']))}
 train_off=np.r_[0,np.cumsum(Ltrain['ep_T']+1)]
 idx=np.searchsorted(offset,chunk['target'][:,P:],side='right')-1
 frame=chunk['target'][:,P:]-offset[idx]
 mask=chunk['valid'][:,P:]&~chunk['first'][:,P:]
 idx=np.maximum(idx,0)
 base=np.array([train_off[keys[(e.shard,e.slot)]] for e in episodes])
 gi=base[idx]+frame
 gi=np.where(mask,gi,1)
 assert (frame[mask]>0).all()
 moved=(pos[gi]!=pos[gi-1]).any(-1)&~sleep[gi-1]
 delta=body[gi]-body[gi-1]
 results=[]
 for i in range(16):
  t=TR.tensors(D.select(chunk,[i]),dev)
  carry=tuple(M.MambaCarry(c.conv[i:i+1].to(dev),c.ssm[i:i+1].to(dev)) for c in saved['carry'])
  with TR.autocast(dev,cfg):
   p=m.perception(t['frames'],t['fixation'])
   f=t['first'][:,P:]
   x=m.belief.tokens(m.belief.percept_embed(M.Percept(*(z[:,P:] for z in p.parts()),p.fix[:,P:])),
                     t['reward'][:,P:],t['terminated'][:,P:],t['action'][:,P:])
   y,_=m.belief(x,carry,f.long().cumsum(1).repeat_interleave(2,1))
   pred=torch.cat([saved['cache'][i:i+1,-1:].to(dev,y.dtype),y[:,1:-1:2]],1)
   hf=m.outcome.features(pred,None)
   rm=-(m.outcome.reward_logp(hf,t['reward'][:,P:]))
  p=p.p.detach().float()
  z=(p[:,P-1:-1]+m.token_forecast(pred.float())-p[:,P:]).square().mean(-1)[0]
  mv=torch.as_tensor(moved[i],device=dev);valid=torch.as_tensor(mask[i],device=dev)
  ch=torch.as_tensor(delta[i,:,1:]!=0,device=dev);ch_asleep=torch.as_tensor((delta[i,:,3]>0)&sleep[gi[i]-1],device=dev)
  loss={'total':z[valid].mean(), 'moved_map':z[mv&valid,:63].sum()/(int(valid.sum())*81),
        'pixel_digits':(z[:,64:67]*ch*valid[:,None]).sum()/(int(valid.sum())*81),
        'asleep_energy_rises':z[ch_asleep&valid,66].sum()/(int(valid.sum())*81), 'reward_forecast':rm[0,valid].mean()}
  g={}
  for n,v in loss.items():
   g[n]=DOSE.G2.flat(torch.autograd.grad(v,params,retain_graph=True,allow_unused=True),params)
  gt=g['total'];cos=lambda a,b:float((a@b)/(a.norm()*b.norm()).clamp_min(1e-30))
  results.append({"loss":{n:float(v.detach()) for n,v in loss.items()},"norm":{n:float(x.norm()) for n,x in g.items()},
                  "moved_cos_total":cos(g['moved_map'],gt),"digit_cos_total":cos(g['pixel_digits'],gt),
                  "energy_events":int((ch_asleep&valid).sum())})
 return {"checkpoint":k,"chunk_length":S_,"streams":results}
if __name__=='__main__':
 from pathlib import Path
 with np.load(S.LABELS/'s0_train_labels.npz') as a:Ltrain={k:a[k] for k in ('ep_T','ep_shard','ep_slot','s_pos','s_sleep','s_body')}
 d={"oracle":oracle()}
 print(d,flush=True)
 for k in (2,10):
  d[str(k)]=gradients(k)
  Path(__file__).with_name('RAW.json').write_text(json.dumps(d,indent=2))
  print(k,"complete",flush=True)
