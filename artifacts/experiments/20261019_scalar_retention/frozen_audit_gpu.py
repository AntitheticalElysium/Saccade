"""Read-only verification of history/current-action cache semantics after gate failure."""
from common import *
def run():
    settings();d=load(OUT/'targets.pt');results={}
    assert not json.loads((OUT/'reference/result.json').read_text())['gate_pass']
    rr=torch.tensor([0,1]);aa=torch.tensor([0,3]);x=d['context'][rr].cuda().float();past=d['past'][rr].cuda();q=aa.cuda()
    for seed in (1,2):
        m=world(seed).cuda().eval();row={}
        with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
            for condition in ('full','latest'):
                b,h=belief(m,x,past,q,repeat=condition=='latest');c=load(OUT/f'reference/belief_s{seed}_{condition}.pt')
                row[condition+'_cache_maxabs']=float((b.float().cpu()-c['b'][rr,aa].float()).abs().max())
                row[condition+'_action_cache_maxabs']=float((h.float().cpu()-c['h'][rr,aa].float()).abs().max())
                row[condition+'_cache_rms']=float((b.float().cpu()-c['b'][rr,aa].float()).square().mean().sqrt())
                exact=[]
                for r0,a0 in zip(rr.tolist(),aa.tolist()):
                    gi=17*r0+a0;lo=(gi//16)*16;ii=torch.arange(lo,lo+16);cr=ii//17;ca=ii%17
                    cb,ch=belief(m,d['context'][cr].cuda().float(),d['past'][cr].cuda(),ca.cuda(),repeat=condition=='latest')
                    off=gi-lo
                    exact.append(float((cb[off].half().float().cpu()-c['b'][r0,a0].float()).abs().max()))
                    exact.append(float((ch[off].half().float().cpu()-c['h'][r0,a0].float()).abs().max()))
                    cb2,ch2=belief(m,d['context'][cr].cuda().float(),d['past'][cr].cuda(),ca.cuda(),repeat=condition=='latest')
                    row[condition+f'_same_input_repeat_{r0}_maxabs']=float((cb2-cb).abs().max())
                row[condition+'_same_batch_cache_maxabs']=max(exact)
            b,h=belief(m,x,past,q)
            torch.manual_seed(SEED+90)
            z=torch.cat((x,torch.randn_like(x[:,:1])),1);ac=torch.cat((past,q[:,None],torch.full_like(q[:,None],16)),1)
            bb,hh=m.backbone_full(z,ac)
            row['dummy_future_leak_maxabs']=float((bb[:,14]-b).abs().max());assert row['dummy_future_leak_maxabs']==0
            assert torch.equal(hh[:,14],h)
        row['batchnorm_modules']=sum(isinstance(z,nn.modules.batchnorm._BatchNorm) for z in m.modules());assert row['batchnorm_modules']==0
        row['input_had15_real_frames']=True;row['current_action_index']=14;row['frozen_cache_contains_17_queries']=c['b'].shape[1]==17
        log(stage='frozen_semantics_measured',seed=seed,measurements=row)
        row['exact_cache_reproduction']=max(v for k,v in row.items() if k.endswith('same_batch_cache_maxabs'))==0
        # Record a failed exact reproduction explicitly; do not silently relax a threshold.
        results[str(seed)]=row;del m,c;torch.cuda.empty_cache()
    ref=json.loads((OUT/'reference/result.json').read_text());assert all(sha(ROOT/p)==h for p,h in ref['source_sha256'].items())
    write(OUT/'frozen_semantics.json',dict(results=results,source_sha256=pins([HERE/'common.py',Path(__file__),*PARENTS.values()]),
         training_updates=0,parents_unchanged=True,scope='Read-only semantics checks, no new fitting or promotion of failed gate'))
    log(stage='frozen_semantics_complete',results=results)
if __name__=='__main__':run()
