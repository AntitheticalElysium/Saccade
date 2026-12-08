"""Check shared read identity and causality on a loaded pilot checkpoint."""

import torch

from .run import C, HERE, M, T3, install


@torch.no_grad()
def main():
    path = HERE/'run/g4-64-value32/model_6.pt'
    model,cfg,_ = T3.load(path,install(4))
    den = model.denoiser
    mem = den.t3
    rows,width,cut = 2,29,22
    dev = T3.DEV
    gen = torch.Generator(device=dev).manual_seed(12021807)

    def rand(*dims):
        return torch.randn(*dims,device=dev,generator=gen)

    x = (rand(rows,width,T3.M.N,16).tanh(),rand(rows,width,T3.M.G,64).tanh(),rand(rows,width,8).tanh())
    read = (rand(rows,width,den.K,den.W),model.record.zero(rows,dev)[:,None].expand(-1,width,-1,-1))
    a = torch.zeros(rows,width,device=dev,dtype=torch.long)
    fix = torch.full((rows,width,2),4,device=dev,dtype=torch.long)
    ids = torch.arange(1,rows+1,device=dev)[:,None].expand(-1,width)
    valid = torch.ones_like(ids,dtype=torch.bool)
    pos = rand(rows,width,2).cumsum(1)
    phases = torch.full_like(a,T3.M.shortcut_code(4,3,den.k_max))

    def score(seq):
        p = C.Packet([],dev)
        p.native_supported = valid
        ctx = {'pos':pos,'route':p,'state':mem.empty(rows)}
        began = mem.solve_calls
        with T3.TR.autocast(dev,cfg):
            predicted = mem.scored(den,seq,(phases,phases),a,read,fix,ids,valid,ctx,None)
        assert mem.solve_calls-began==4
        parts = ctx['run']['reads']
        for i,x in enumerate(parts):
            assert torch.equal(x[rows],parts[mem.writer(i)][rows])
        state = ctx['run']['new_state']
        assert all(state[k].shape[1]==4 for k in ('P','Wd','pend_h'))
        return predicted,parts

    first, reads = score(x)
    mutated = tuple(torch.cat([p[:,:cut],-p[:,cut:]],dim=1) for p in x)
    second, alt = score(mutated)
    for a,b in zip(first,second):
        torch.testing.assert_close(a[:,:cut],b[:,:cut],rtol=0,atol=0)
    end = min(width,cut+mem.window+1)
    for a,b in zip(reads,alt):
        # The read at t can include source observations through t-window-1.
        torch.testing.assert_close(a[rows][:,:end],b[rows][:,:end],rtol=0,atol=0)
    assert any(not torch.equal(a[rows][:,end:],b[rows][:,end:]) for a,b in zip(reads,alt))
    M.atomic_json(HERE/'run/causal.json',{'solves':4,'read_sites':8,'future_change_prefix_bit_equal':True,
                                         'historical_write_delay_exact':True})


if __name__=='__main__':
    main()
