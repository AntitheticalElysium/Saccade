"""Audit the sensor and first eligible donor, then vary the differential error across a revisit."""
import hashlib,json
import numpy as np
import torch
from .crossed import OUT,PARENT,E,router_with_time
from saccade import data as D,train as T,model as M
from importlib import import_module
panels=import_module('artifacts.experiments.20261211_orthogonal_place.panels')
OFF=panels.OFF

def corpus(cfg):
    result={}
    splits=D.load_split(cfg)
    for name,eps in [('train',splits['train']+splits['monitor']),('dev',splits['dev'])]:
        with np.load(T.ROOT/cfg['memory']['sensor']/f's0_{name}_labels.npz') as z:
            lengths=z['ep_T'];p=z['s_pos'].astype(int);actions=z['t_action']
            start=np.r_[0,np.cumsum(lengths+1)[:-1]];index=dict(zip(zip(z['ep_shard'],z['ep_slot']),start))
            valid=np.ones(len(p)-1,bool);valid[start[1:]-1]=False
            d=np.diff(p,axis=0)[valid];size=np.abs(d).sum(-1);commands=np.isin(actions,[1,2,3,4])
            mismatches=frames=0
            for ep in eps:
                t=np.arange(ep.T+1);i=index[ep.shard,ep.slot]
                real=p[i+t]-p[i];sensor=D.position(cfg['memory']['sensor'],ep,t)
                mismatches+=np.any(real!=sensor,axis=1).sum();frames+=len(real)
            result[name]=dict(episodes=len(eps),frames=frames,transitions=len(size),invalid=int((size>1).sum()),max_step=int(size.max()),
                  moving=int((size>0).sum()),movement_commands=int(commands.sum()),command_without_motion=int((commands&(size==0)).sum()),position_mismatches=int(mismatches))
    return result

def aggregation(rows):
    out={}
    for config in sorted({r['config'] for r in rows}):
        s=[v for v in rows if v['config']==config];z=lambda k:sum(t[k] for t in s)
        n=z('routed')
        out[config]={k:z(k) for k in ('eligible','routed','physical','same_terrain','offsets_agree','history_uses','history_correct','dropped_moves','moved')}
        out[config]['correct_rate']=z('physical')/max(1,n)
        out[config]['med_episode_final_l1']=float(np.median([v['final_l1'] for v in s]))
    return out

@torch.no_grad()
def main():
    torch.set_num_threads(2);cfg=T.load_cfg();m=M.M0(cfg);T.set_location(m,cfg);mem=m.denoiser.place
    routing=router_with_time();plan=json.loads((PARENT/'panels.json').read_text())['panels'];rows=[]
    for panel in ['replicate','ordinary','untouched']:
        specs=plan[panel];split=specs['split'];absolute,views,index=panels.raw_labels(split)
        games={e.key:e for e in D.load_split(cfg)[split]}
        for item in specs['items']:
            e=games[item['key']];N=item['length'];first=index[e.shard,e.slot];truth=absolute[first:first+N].astype(int)
            terrain=views[first:first+N];p=truth-truth[0];d=np.diff(p,axis=0,prepend=p[:1]);moves=np.flatnonzero(d.any(1))
            selected=np.arange(71,N,16) if panel=='ordinary' else np.arange(N-249,N,16)
            archive=panels.facts(truth,terrain)['archive'];seed=int(hashlib.sha256(e.key.encode()).hexdigest()[:8],16)
            patterns={'clean':p,'translated':p+[2,-3]}
            if len(moves):
                idx=moves[len(moves)//2]
                patterns['one_missed']=p.copy();patterns['one_missed'][idx:]-=d[idx]
            for rep in range(3):
                u=np.random.default_rng(seed+rep*823).random(N)
                for rate in (.002,.01,.02,.10):
                    dd=d.copy();dd[u<rate]=0
                    patterns[f'drop{rate:.3f}_draw{rep}']=dd.cumsum(0)
            # One unreported missed movement immediately before the scored return,
            # tested on a factual anchor and factual write history by shifting only the queries.
            patterns['query_only_plus_one']=p
            ts=torch.tensor(selected[None]);uid=torch.ones_like(ts)
            for key,path in patterns.items():
                pos=torch.from_numpy(path);qpose=pos[selected].clone()
                if key=='query_only_plus_one':qpose[:,0]+=1
                seen=torch.cat([torch.ones(N,1,dtype=torch.long),torch.arange(N)[:,None],pos],1)[None]
                _,a=routing(mem,seen,uid,ts,qpose[None],torch.ones_like(ts,dtype=torch.bool))
                diff=path-p
                row=dict(panel=panel,episode=e.key,config=key,eligible=int(archive[selected].sum()),routed=0,physical=0,same_terrain=0,
                         offsets_agree=0,history_uses=0,history_correct=0,final_l1=int(np.abs(diff[-1]).sum()),moved=len(moves),
                         dropped_moves=int(np.sum(np.any(np.diff(path,axis=0,prepend=path[:1])!=d,axis=1))))
                if a is not None:
                    t=selected[a.time.numpy()];src=a.src.numpy();dst=a.dst.numpy();old=a.first_time[a.group].numpy()
                    goodmap=(dst<63)&(src<63);ix=np.flatnonzero(goodmap);ix=ix[archive[t[ix],dst[ix]]]
                    t,src,dst,old=[v[ix] for v in (t,src,dst,old)]
                    right=((truth[t]+OFF[dst])==(truth[old]+OFF[src])).all(-1)
                    same=terrain[t,dst]==terrain[old,src]
                    eq=(diff[t]+(np.array([1,0]) if key=='query_only_plus_one' else 0)==diff[old]).all(-1)
                    row.update(routed=len(t),physical=int(right.sum()),same_terrain=int(same.sum()),offsets_agree=int(eq.sum()),
                               agree_but_wrong=int((eq&~right).sum()),different_but_right=int((~eq&right).sum()))
                    for j,k,so,to in zip(t,old,src,dst):
                        eligible=(path[:j-mem.window]==path[k]).all(1);n=int(eligible.sum())
                        row['history_uses']+=n
                        row['history_correct']+=int(((truth[:j-mem.window][eligible]+OFF[so])==(truth[j]+OFF[to])).all(1).sum())
                rows.append(row)
        print('finished',panel,flush=True)
    out={p:aggregation([r for r in rows if r['panel']==p]) for p in plan if any(r['panel']==p for r in rows)}
    (OUT/'route.json').write_text(json.dumps(dict(corpus=corpus(cfg),summary=out,rows=rows),indent=1)+'\n')
if __name__=='__main__':main()
