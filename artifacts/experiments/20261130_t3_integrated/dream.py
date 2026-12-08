"""Controlled short self-fed dreams using the existing T3 bank and sampler."""

from collections import defaultdict, deque
import copy
import json
from types import MethodType

import numpy as np
import torch

from .run import C, HERE, NATIVE, T3, RouteProvider


M = T3.M
START_FRAME = 96
HORIZON = 8
EPISODES = 16


class Stream:
    def __init__(self, model, pos, plan):
        self.den, self.mem = model.denoiser, model.denoiser.t3
        self.pos, self.plan = pos, plan
        size = len(pos)
        state = self.mem.empty(size)
        self.writers = getattr(self.mem,'writers',tuple(range(len(self.mem.banks))))
        self.reader_slots = [self.mem.store_slot(i) for i in range(len(self.mem.banks))] if hasattr(self.mem,'store_slot') else list(self.writers)
        self.state = [{'P':state['P'][:,i],'Wd':state['Wd'][:,i],'uid':state['uid']} for i in range(len(self.writers))]
        self.pending = deque()
        self.cache = self.den.new_cache()
        self.episode = torch.arange(1,size+1,device=pos.device)[:,None]
        self.valid = torch.ones_like(self.episode,dtype=torch.bool)

    def fork(self):
        z = copy.copy(self)
        z.state = self.state.copy()
        z.pending = self.pending.copy()
        return z

    def read(self,t,fix,mode):
        pending = self.pending.popleft() if len(self.pending)>self.mem.window else None
        route = None
        if mode=='compiled':
            e = self.episode.cpu().numpy()
            route = self.plan.lookup(e,np.full_like(e,t),np.ones_like(e,dtype=bool))
            if route.rows:
                # The solve below reads the current frame after an eligible write.
                route.group_time = torch.ones_like(route.group_time)
        tokens = []
        for store,i in enumerate(self.writers):
            bank = self.mem.banks[i]
            with torch.autocast('cuda',enabled=False):
                q = self.mem.feature(i,self.pos[:,t:t+1])
                if mode=='empty':
                    values = q @ bank.W2_0.T
                else:
                    if pending is None:
                        keys, vals, wts = torch.zeros_like(q), q.new_zeros(len(q),1,T3.SLOTS*self.mem.c), q.new_ones(len(q),1)
                        wrote = self.valid & False
                    else:
                        keys, vals, wts = pending[store]
                        wrote = self.valid
                    valid = self.valid.expand(-1,2)
                    factors = {} if route and route.rows else None
                    out,state = self.mem.solve(i,keys,vals,wts,wrote,self.episode,self.episode.expand(-1,2),valid,
                                               self.state[store],q.expand(-1,2,-1),valid,1,factors)
                    self.state[store] = state
                    values = out[:,1:]
                    if factors is not None:
                        slots = values.unflatten(-1,(T3.SLOTS,self.mem.c)).clone()
                        slots[route.lane,route.time,route.dst] = C.grouped_reads(self.mem,i,factors,route)
                        values = slots.flatten(-2)
                    if hasattr(self,'restrict_read'):
                        values = self.restrict_read(t,route,q,bank,values)
            tokens.append(self.mem.tokens(values.unflatten(-1,(T3.SLOTS,self.mem.c)),fix))
        self.mem.rollout = dict(reads=[tokens[i] for i in self.reader_slots],capture=None)

    def commit(self,t,obs,act,condition,fix,cfg,gen):
        box = self.mem.rollout
        box['capture'] = [None]*len(self.mem.banks)
        self.cache = M.context_pass(self.den,obs,act,condition,fix,self.cache,cfg,gen)
        states = []
        for i in self.writers:
            h = box['capture'][i]
            assert h is not None
            v = self.mem.value(i,h,fix)
            with torch.autocast('cuda',enabled=False):
                k = self.mem.feature(i,self.pos[:,t:t+1])
                w = self.mem.weight(i,v)
            states.append((k,v,w))
        self.pending.append(tuple(states))
        self.mem.rollout = None


def enable_stream(model):
    den = model.denoiser
    mem = den.t3
    mem.rollout = None
    for i,block in enumerate(den.blocks):
        def inject(_block,x,i=i):
            run = mem.rollout
            if run is None:
                return x
            w = mem.banks[i]
            if x.shape[2]==M.G:
                glimpse = run['reads'][i][:,:,M.N:M.N+M.G]
                return x + (w.gate*w.out(glimpse.to(x.dtype))).to(x.dtype)
            assert x.shape[1]==1 and x.shape[2]>=T3.NT
            if run['capture'] is not None:
                run['capture'][i] = x[:,:,:T3.NT]
            add = (w.gate*w.out(run['reads'][i].to(x.dtype))).to(x.dtype)
            return torch.cat((x[:,:,:T3.NT]+add,x[:,:,T3.NT:]),2)
        block.t3_add = MethodType(inject,block)


def compiled_prefix(mem,pos):
    size,length,_ = pos.shape
    P = T3.CTX_P
    ids = np.broadcast_to(np.arange(1,size+1)[:,None],(size,length+P)).copy()
    valid = np.broadcast_to(np.arange(-P,length)[None]>=0,ids.shape).copy()
    ts = np.broadcast_to(np.arange(-P,length)[None],ids.shape).copy()
    mapper = RouteProvider()
    mapper.start(mem)
    mapper.add(mem,torch.cat([pos.new_zeros(size,P,2),pos],1),ids,ts,valid)
    mapper.plans.freeze(build_dense=False)
    return mapper.plans


def prepare_panel(cfg):
    dev = [e for e in T3.D.load_split(cfg)['dev'] if e.T>=256]
    es = T3.CFG['eval']
    sub = [dev[i] for i in np.random.default_rng(es['seed']).choice(len(dev),es['episodes'],replace=False)]
    _,origins = T3.AU.parts_from_dev(sub)
    labels = T3.label_tables(sub,origins,T3.CFG['memory']['window']+1,es['reach'])
    last = START_FRAME+HORIZON
    chosen = np.flatnonzero([int((a['kind'][START_FRAME:last]==2).sum())>=4 for a in labels])[:EPISODES]
    assert len(chosen)>4, len(chosen)
    print('dream starts',chosen.tolist(),flush=True)
    return sub,labels,chosen


@torch.no_grad()
def evaluate(weights, tag, install_fn=T3.install):
    model,cfg,_ = T3.load(weights,install_fn)
    enable_stream(model)
    sub,labels,chosen = prepare_panel(cfg)
    BATCH = 4
    rows = defaultdict(list)
    for j in range(0,len(chosen),BATCH):
        e = chosen[j:j+BATCH]
        k = len(e)
        L = START_FRAME+HORIZON
        recs = [[(ep,b+1,t,4,4) for t in range(L)] for b,ep in enumerate(e)]
        chunk = T3.TR.tensors(T3.D.gather(sub,recs),T3.DEV)
        pos = np.stack([lab['pos'][:L]-lab['pos'][0] for lab in (labels[a] for a in e)])
        pos = torch.as_tensor(pos,device=T3.DEV,dtype=torch.float32)
        table = compiled_prefix(model.denoiser.t3,pos)
        native = Stream(model,pos,table)
        chance = torch.Generator(device=T3.DEV).manual_seed(161043+j)
        cut = START_FRAME
        frames = chunk['frames']
        fs = chunk['fixation']
        act,prev = chunk['action'],chunk['prev_action']
        with T3.TR.autocast(T3.DEV,cfg):
            obs = model.perception(frames,fs)
            x = obs.parts()
            observed = M.Percept(*(p[:,:cut] for p in x),fs[:,:cut])
            rin,states = model.record.scan(model.record.input(*observed.parts()[:2],fs[:,:cut]),
                                           chunk['first'][:,:cut],model.record.zero(k,T3.DEV))
            embed = model.belief.percept_embed(observed,states)
            y,carry = model.belief(model.belief.tokens(embed,chunk['reward'][:,:cut],chunk['terminated'][:,:cut],act[:,:cut]),
                                   model.belief.initial(k,T3.DEV))
            pred = torch.cat([y[:,:1]*0,y[:,1::2][:,:-1]],1)
            belief = model.belief.memory(pred)
            for t in range(cut):
                fix = fs[:,t:t+1]
                native.read(t,fix,'compiled')
                native.commit(t,tuple(p[:,t:t+1] for p in x),prev[:,t:t+1],(belief[:,t:t+1],rin[:,t:t+1]),fix,cfg,chance)
            dims = [p.shape[2:] for p in x]
            branch_rng = chance.get_state()
            for route in ('compiled','empty'):
                chance.set_state(branch_rng)
                stream = native.fork()
                past, bp, st = carry, y[:,-1:], states[:,-1]
                for t in range(cut,L):
                    fix, pa = fs[:,t:t+1],prev[:,t:t+1]
                    cond = (model.belief.memory(bp),st[:,None])
                    stream.read(t,fix,route)
                    z = M.sample(model.denoiser,dims,pa,cond,fix,stream.cache,cfg,chance)
                    stream.commit(t,z,pa,cond,fix,cfg,chance)
                    _, st_ = model.record.scan(model.record.input(z[0],z[1],fix),chunk['first'][:,t:t+1],st)
                    e_z = model.belief.percept_embed(M.Percept(*z,fix),st_)
                    h = model.outcome.features(bp[:,0],e_z[:,0]).float()
                    reward = model.outcome.sample_reward(h,chance)
                    done = torch.rand(k,device=T3.DEV,generator=chance) > model.outcome.cont_logit(h,reward).float().sigmoid()
                    b_new,past = model.belief(model.belief.tokens(e_z,reward[:,None],done[:,None],act[:,t:t+1]),past)
                    bp,st = b_new[:,1:2],st_[:,0]
                    p_loss,g_loss,v_loss = [(zz[:,0].float()-real[:,t].float()).square().flatten(1) for zz,real in zip(z,x)]
                    per_cell = p_loss.reshape(k,M.N,-1).sum(-1).cpu().numpy()
                    cols = np.stack([labels[i]['kind'][t] for i in e])
                    exact = np.array([labels[i]['exact_at'][t]>=0 for i in e])
                    archived = cols==2
                    vals = {'full':(p_loss.sum(1)+g_loss.sum(1)+v_loss.sum(1)).cpu().numpy()}
                    for name,mask in [('archived',archived),('exact',archived&exact[:,None]),('shifted',archived&~exact[:,None]),('new',cols==3)]:
                        vals[name] = (per_cell[:,:T3.MAP]*mask).sum(-1)
                        if route=='compiled':
                            rows['count_'+name].append(mask.sum(-1))
                    for name,value in vals.items():
                        rows[route+'/'+name].append(value)
                    if route=='compiled':
                        rows['ep'].append(e)
                        rows['step'].append(np.full(k,t-cut+1))
        print(tag,'completed starts',min(j+BATCH,len(chosen)),flush=True)
    return {key:np.concatenate(value) for key,value in rows.items()}


if __name__=='__main__':
    base = evaluate(NATIVE,'original_T3')
    native = evaluate(HERE/'run/native_64_128_host/model_128.pt','matched_native')
    end = evaluate(HERE/'run/integrated_64_128_host/model_128.pt','integrated')
    for k in ('ep','step','count_archived','count_exact','count_shifted','count_new'):
        np.testing.assert_array_equal(base[k],end[k])
        np.testing.assert_array_equal(base[k],native[k])
    ep = base['ep']
    draws = np.random.default_rng(142833).integers(1<<30,size=(6000,len(np.unique(ep))))
    result = {name:{kind:T3.paired(a[x+'/'+kind],b[y+'/'+kind],ep,draws) for kind in ('full','archived','exact','shifted','new')}
              for name,a,x,b,y in [('original_vs_empty',base,'compiled',base,'empty'),
                                   ('native_vs_empty',native,'compiled',native,'empty'),
                                   ('integrated_vs_empty',end,'compiled',end,'empty'),
                                   ('integrated_vs_matched_native',end,'compiled',native,'compiled'),
                                   ('integrated_vs_original',end,'compiled',base,'compiled')]}
    result['counts'] = {k:int(v.sum()) for k,v in base.items() if k.startswith('count_')}
    result['starts'] = int(len(np.unique(ep)))
    result['horizon'] = HORIZON
    np.savez(HERE/'dream_rows.npz',**{arm+'/'+k:v for arm,rows in [('original',base),('native',native),('integrated',end)]
                                    for k,v in rows.items()})
    (HERE/'dream.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result),flush=True)
