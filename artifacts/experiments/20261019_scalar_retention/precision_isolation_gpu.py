"""One fixed batch, no fitting: identify precision/mode parity with saved features."""
from common import *
def run():
    settings();d=load(OUT/'targets.pt');m=world(1).cuda().eval()
    x=d['context'][torch.zeros(16,dtype=torch.long)].cuda().float();p=d['past'][torch.zeros(16,dtype=torch.long)].cuda();a=torch.arange(16,device='cuda')
    cache=load(OUT/'reference/belief_s1_full.pt')['b'][0,:16].float()
    rows={};values={}
    with torch.inference_mode():
        for mode,enabled,cache_enabled in [('bf16',True,True),('bf16_no_autocast_cache',True,False),('fp32',False,True)]:
            with torch.autocast('cuda',dtype=torch.bfloat16,enabled=enabled,cache_enabled=cache_enabled):b,h=belief(m,x,p,a)
            b=b.half().float().cpu();values[mode]=b
            rows[mode]=dict(maxabs=float((b-cache).abs().max()),rms=float((b-cache).square().mean().sqrt()))
    for k,v in values.items():rows[k]['rms_vs_fp32']=float((v-values['fp32']).square().mean().sqrt())
    write(OUT/'precision_isolation.json',dict(results=rows,source_sha256=pins([Path(__file__),HERE/'common.py',PARENTS[1]]),
        flags=dict(tf32_matmul=torch.backends.cuda.matmul.allow_tf32,tf32_cudnn=torch.backends.cudnn.allow_tf32,precision=torch.get_float32_matmul_precision(),
        triton=os.environ.get('TRITON_F32_DEFAULT'),cudnn_benchmark=torch.backends.cudnn.benchmark,cudnn_deterministic=torch.backends.cudnn.deterministic),
        scope='One fixed seed1 full-history first extraction batch; no fitting or cache alteration'))
    log(stage='precision_isolation',results=rows)
if __name__=='__main__':run()
