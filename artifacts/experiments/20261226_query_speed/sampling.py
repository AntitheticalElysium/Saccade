"""Per-frame sampling with abstention odds fixed to their training value."""
import math,torch

def indices(n,draw,size,power,reference=5120):
    if power==0:
        slots=(draw*n[:,None]).long()
        return slots,math.log(reference/size)
    assert power in (1,2)
    j=torch.arange(size+1,device=n.device)
    n=n[:,None]
    # Construct shared boundaries once. The last boundary is exactly n.
    shape=(j.float()/size)
    if power==2:shape=shape.square()
    e=torch.where(n>=size,j+((n-size)*shape).long(),(n*j)//size)
    width=e[:,1:]-e[:,:-1]
    u=(draw*width).long().minimum((width-1).clamp(min=0))
    slot=torch.where(width>0,n-1-e[:,:-1]-u,n)
    weight=(width.float().clamp_min(1)*(reference/n.clamp_min(1).float())).log()
    return slot,weight

def pick(n,draw,dev,mode):
    size,power,budget=mode
    u=draw if torch.is_tensor(draw) else torch.rand(len(n),size,device=dev,generator=draw)
    assert u.shape==(len(n),size)
    return indices(n,u,size,power,budget)

def edits(mode):
    return [
        ('        if every:\n            r = torch.arange','        weight = 0.\n        if every:\n            r = torch.arange'),
        ('r = (torch.rand(len(n), self.entries, device=dev, generator=draw) * n[:, None]).long()','r,weight=pick(n,draw,dev,mode)'),
        ('torch.where(ok, 0., -1e4)','torch.where(ok, weight, -1e4)')]

def change(func,mode):
    from variants import replacement
    return replacement(func,edits(mode),pick=pick,mode=mode)

def simple():
    n=torch.tensor([0,1,2,63,80,128,129,1327,8100,109437])
    for p in (1,2):
        for m in (128,640,1280,2560):
            r,bias=indices(n,torch.rand(len(n),m),m,p)
            assert ((r>=0)&(r<=n[:,None])).all()
            valid=r<n[:,None]
            normalized=(valid*bias.exp()).sum(1)[1:]
            torch.testing.assert_close(normalized,torch.full_like(normalized,5120))
            for i,N in enumerate(n.tolist()):
                chosen=r[i,valid[i]]
                assert len(chosen)==min(N,m)==len(torch.unique(chosen))
                if N<=m:assert torch.equal(chosen.flip(0),torch.arange(N))
    print('support, partitions, empty histories and constant-score mass pass')
if __name__=='__main__':simple()
