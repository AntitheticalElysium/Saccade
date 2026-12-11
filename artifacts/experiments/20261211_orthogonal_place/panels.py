"""Fresh evaluation cohorts selected from factual support alone."""
import json
import numpy as np
from pathlib import Path
from saccade import train as T,data as D

HERE=Path(__file__).parent;OUT=HERE/'run'
OLD=HERE.parent/'20261211_linear_capacity/run'
OFF=np.stack((np.arange(63)//9-3,np.arange(63)%9-4),1)

def raw_labels(split):
    cfg=T.load_cfg()
    name="train" if split=="monitor" else split
    with np.load(T.ROOT/cfg["memory"]["sensor"]/f"s0_{name}_labels.npz") as z:
        index=dict(zip(zip(z['ep_shard'],z['ep_slot']),np.r_[0,np.cumsum(z['ep_T']+1)[:-1]]))
        return z['s_pos'],z['s_view'].reshape(len(z['s_pos']),-1),index

def facts(pos,view):
    n=len(pos);x=pos[:,None,:].astype(int)+OFF
    valid=((x>=0)&(x<64)).all(-1);ts,cell=np.nonzero(valid)
    xy=x[ts,cell];site=xy[:,0]*64+xy[:,1]
    order=np.argsort(site,kind='stable');site=site[order];ts=ts[order];cell=cell[order]
    same=site[1:]==site[:-1];seen=np.r_[False,same]
    prev=np.r_[-99999,ts[:-1]]
    archived=seen&(ts-prev>8)
    kinds=view[ts,cell];latest_changed=np.r_[False,same&(kinds[1:]!=kinds[:-1])]
    # Carry last observed change for each world cell and give previously seen
    # new content at least five steps to become eligible for writing.
    epoch=site*(n+2)
    last=np.maximum.accumulate(epoch+np.where(latest_changed,ts+1,0))-epoch-1
    known_change=archived&(last>=0)&(ts-last>=5)&~latest_changed
    _,first,icode=np.unique(pos,axis=0,return_index=True,return_inverse=True)
    exact=(ts-first[icode[ts]])>=5
    result={}
    for k,v in (('archive',archived),('exact',archived&exact),('shifted',archived&~exact),('new',~seen),
                ('changed',known_change),('unseen_change',archived&latest_changed),('stable',archived&~known_change&~latest_changed)):
        result[k]=np.zeros((n,63),bool);result[k][ts,cell]=v
    source=np.maximum.accumulate(np.where(latest_changed,np.arange(len(ts)),0))
    stale=np.zeros((n,63),np.int64);stale[ts,cell]=kinds[np.maximum(source-1,0)]
    result["old_kind"]=stale;result["kind"]=view[:,:63].astype(np.int64)
    return result

def main():
    cfg=T.load_cfg();splits=D.load_split(cfg);rng=np.random.default_rng(811205)
    excluded=set()
    for panel in ('ordinary','stress','confirmation'):
        excluded.update(json.load(open(OLD/f'{panel}_native.json'))['episode_keys'])
    chosen={};inventory={}
    for split in ('dev','monitor'):
        pos,view,index=raw_labels(split);items=[]
        for e in splits[split]:
            if e.key in excluded or e.T<256:continue
            st=index[e.shard,e.slot];length=min((e.T+1)//64*64,2048)
            xy=pos[st:st+length]; data=facts(xy,view[st:st+length])
            counts=int(data['changed'].sum());seen=int(data['unseen_change'].sum())
            items.append(dict(key=e.key,length=length,unique=len(np.unique(xy,axis=0)),changes=counts,unseen=seen))
        inventory[split]=dict(eligible=len(items),changed_episodes=sum(i['changes']>0 for i in items),changed_revisits=sum(i['changes'] for i in items))
        if split=='dev':
            # Reserve change-rich episodes before the blind random and load cohorts.
            changed=[i for i in items if i['changes']>0]
            changed=sorted(changed,key=lambda i:-i['changes'])[:24]
            chosen['changes']=dict(split=split,items=changed)
            excluded.update(i['key'] for i in changed)
            pool=[i for i in items if i['key'] not in excluded]
            take=rng.choice(len(pool),min(64,len(pool)),replace=False)
            ids=[dict(pool[j],length=256) for j in take]
            chosen['ordinary']=dict(split=split,items=ids)
            excluded.update(i['key'] for i in ids)
            pool=[i for i in items if i['key'] not in excluded and i['length']>=640]
            chosen['load']=dict(split=split,items=sorted(pool,key=lambda i:-i['unique'])[:16])
        else:
            chosen['replicate']=dict(split=split,items=sorted([i for i in items if i['length']>=1024],key=lambda i:-i['unique'])[:16])
    for nm,x in chosen.items():
        print(nm,len(x['items']),sum(j['length'] for j in x['items']),[i['unique'] for i in x['items'][:5]],flush=True)
    (OUT/'panels.json').write_text(json.dumps(dict(panels=chosen,availability=inventory),indent=2)+'\n')
if __name__=='__main__':main()
