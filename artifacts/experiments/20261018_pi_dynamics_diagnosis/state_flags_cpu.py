"""Reuse the original sleep reader for imagined-scene movement consistency."""
from common import *
import direct_coherence as C

def run():
    torch.set_num_threads(4);bank=load(BASE/'snap_bank_readers.pt');head=bank['heads']['sleep']
    rows={};sources=[Path(__file__),HERE/'common.py',BASE/'snap_bank_readers.pt']
    p=load(BASE/'panel.pt');sources.append(BASE/'panel.pt')
    rows['actual']=C._linear(head,p['tokens'][:,15:32,31].float(),True)[...,0]
    for name in NAMES:
        f=BASE/f'transport/recursion_samples_{name}.pt';sources.append(f);x=load(f)
        rows[name]=C._linear(head,x[...,31,:].float(),True)[...,0]
    save(OUT/'state_flags.pt',dict(values=rows,source_sha256=pins(sources)))
    print('state flags complete')
if __name__=='__main__':run()
