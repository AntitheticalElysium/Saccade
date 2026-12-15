"""Compare exact signed-butterfly candidate selection with an explicit dense basis."""
import argparse,json,time
import numpy as np
import torch
from .bank import CAPACITY,codebook
from .structured import factors,device_factors,energy
from .train_arm import OUT


def test(device):
    torch.set_num_threads(1);torch.manual_seed(44020)
    b=codebook('mub',256,'cpu').numpy();report={}
    h=np.array([[(-1)**int(i&j).bit_count() for j in range(256)] for i in range(256)],dtype='f')/16
    tables=factors()
    for t,(s,o,idx) in enumerate(tables,1):
        z=o[:,None]*h[idx]*s[None,:];true=b[t*256:(t+1)*256]
        np.testing.assert_array_equal(z[:len(true)],true)
    report['entries_exact']=int((CAPACITY-256)*256)
    report['extra_factor_bytes']=sum(a.nbytes for table in tables for a in table)
    if device=='cuda':
        tables=device_factors(device);book=torch.from_numpy(b).cuda()
        with torch.no_grad():
            for B in (1,4):
                V=torch.randn(B,1312,device=device);half=torch.randn(B,256,1312,device=device).half();W=half.float()
                for basis,(lo,hi) in enumerate([(256,512),(512,702)]):
                    n=hi-lo;c=book[lo:hi];f=tables[basis]
                    def dense():return ((c@W-V[:,None])**2).sum(-1)
                    def fast():return energy(half,V,f)[:,:n]
                    signbook=c.half().expand(B,-1,-1)
                    def half_gemm():
                        projected=torch.ops.aten.bmm.dtype(signbook,half,torch.float32)
                        return ((projected-V[:,None])**2).sum(-1)
                    base=dense();actual=fast()
                    rel=float((actual-base).abs().div(base).max())
                    assert rel<2e-5 and torch.equal(actual.argmin(-1),base.argmin(-1)),rel
                    def clock(fn):
                        for _ in range(20):fn()
                        torch.cuda.synchronize()
                        rounds=[]
                        for _ in range(5):
                            begin=time.perf_counter()
                            for trial in range(100):fn()
                            torch.cuda.synchronize();rounds.append((time.perf_counter()-begin)*10)
                        return float(np.median(rounds))
                    dense_ms=clock(dense);fast_ms=clock(fast);half_ms=clock(half_gemm);hscore=half_gemm()
                    # A Tensor-Core implementation is another practical baseline.
                    torch.backends.cuda.matmul.allow_tf32=True
                    approx=dense();tf=clock(dense)
                    torch.backends.cuda.matmul.allow_tf32=False
                    report[f'{B}_{n}']=dict(dense_ms=dense_ms,butterfly_ms=fast_ms,tf32_ms=tf,relative_error=rel,
                            tf32_relative_error=float((approx-base).abs().div(base).max()),tensorcore_ms=half_ms,
                            tensorcore_relative_error=float((hscore-base).abs().div(base).max()))
    (OUT/f'structured_{device}.json').write_text(json.dumps(report,indent=2)+'\n');print(report)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--device',default='cpu');test(**vars(p.parse_args()))
