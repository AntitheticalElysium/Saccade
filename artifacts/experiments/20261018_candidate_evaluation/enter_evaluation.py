"""Evaluate existing PI_ENTER on DV16 roots, frozen CUDA inference only."""
import os
os.environ.setdefault('TRITON_F32_DEFAULT','ieee')
import gc,json,time
import torch
from torch.nn import functional as F
from common import ROOT,HERE,OUT,load,sha,write,summarize
from fit_readers import health
import dv16 as DV
import direct_train as BASE
import direct_model as DM
import transport_model as TM
import pi_canvas as PC
from d4mj.train import autocast_context

@torch.inference_mode()
def one_pass(w,ctx,acts_full,g,gi,config,head,codes,scroll,enabled=True):
    n=len(acts_full);acts=acts_full.cuda();hist=[ctx[j][None].expand(n,-1,-1).float().cuda() for j in range(len(ctx))]
    origin=torch.zeros(n,2,dtype=torch.long);seen=torch.zeros(n,PC.ROWS*PC.COLS,dtype=torch.bool)
    shifts=torch.as_tensor(scroll.SHIFTS)
    def mark(fr):
        addr=PC.cells(origin)[:,PC.MAPCELLS];seen.scatter_(1,addr,True)
    mark(ctx[0][None].expand(n,-1,-1))
    est=scroll.estimate(ctx[None,:-1].float(),ctx[None,1:].float())[0]
    for j in range(1,len(ctx)):
        origin+=shifts[est[j-1]];mark(ctx[j][None].expand(n,-1,-1))
    result=[];innovated=0
    for k in range(1,17):
        length=len(hist);start=max(0,length-15);i=length-1-start
        fr=torch.stack(hist[start:],1);fr=torch.cat([fr,torch.zeros_like(fr[:,:1])],1)
        ac=F.pad(acts[:,start:length],(0,1))
        with autocast_context(config):
            belief,ha=w.backbone_full(fr,ac)
            copy,gen,logit,enter,sl=w.afterstate_parts(fr,ac,belief,ha)
            after=torch.where(((logit>0)|enter)[...,None],gen,copy)
            next_origin=origin+shifts[sl[:,i].argmax(-1).cpu()]
            addr=PC.cells(next_origin)
            if enabled:
                site=enter[:,i,:63]&~seen.gather(1,addr).cuda()
                where=site.nonzero()
                if len(where):
                    lg=head(belief[:,i].float())[where[:,0],where[:,1]]
                    u=torch.rand(lg.shape,generator=gi).clamp(1e-12,1-1e-12).cuda()
                    choice=(lg-torch.log(-torch.log(u))).argmax(-1)
                    after=after.clone();after[where[:,0],i,where[:,1]]=codes[choice].to(after.dtype)
                    innovated+=len(where)
            noise=DM.draw_noise((n,fr.shape[1]),g)[0].cuda();gum=TM.draw_gumbel((n,fr.shape[1]),g)[0].cuda()
            mixed,_=w.completion.operate(after,w.completion.trunk(belief,noise),gum)
            nxt=F.layer_norm(mixed,(192,))[:,i].float()
        origin=next_origin;mark(nxt.cpu());hist.append(nxt);result.append(nxt.half().cpu())
    return torch.stack(result,1),innovated

@torch.inference_mode()
def run():
    torch.set_num_threads(4);torch.manual_seed(20261018);config=BASE.settings()
    roots=load(OUT/'roots.pt');rt=load(OUT/'root_tokens.pt')['tokens'];bank=load(DV.A5.BASE/'snap_bank_readers.pt');hud=bank['heads']['hud']
    codes=load(PC.CODES)['codes'].float().cuda();scroll=DV.A5.load_scroll();roothealth=health(rt[:,-1,63:].float(),hud)
    for seed in (1,2):
        name=f'pi_enter_s{seed}';dest=OUT/f'{name}.pt'
        if dest.exists():continue
        weight=DV.A5.BASE/f'transport/pi_seed{seed}/pi_u3000.pt';hp=weight.with_name('innov_u1500.pt')
        w=DV.load_world('pi',f'pi_seed{seed}/pi_u3000.pt');w.requires_grad_(False)
        head=torch.nn.Linear(256,4096).cuda().eval();head.load_state_dict(load(hp)['head']);head.requires_grad_(False)
        pins={str(p.relative_to(ROOT)):sha(p) for p in (weight,hp,PC.CODES,HERE/'enter_evaluation.py',HERE/'PROTOCOL.md',
            HERE/'common.py',HERE/'fit_readers.py',DV.A5.BASE/'snap_bank_readers.pt',
            ROOT/'artifacts/experiments/20261015_whiteboard/pi_model.py',
            ROOT/'artifacts/experiments/20261015_whiteboard/pi_canvas.py',
            ROOT/'artifacts/experiments/20261012_oracle/transport_model.py',
            OUT/'roots.pt',OUT/'root_tokens.pt')}
        acts=torch.stack([torch.cat([roots['rows'][0]['led'][1:8],torch.tensor([a]),roots['rows'][0]['rec']]) for a in range(17)])
        # Exact wrapper check: separate RNGs; no scientific output contributes here.
        g1=torch.Generator().manual_seed(901);g2=torch.Generator().manual_seed(901);gi=torch.Generator().manual_seed(902)
        reference=DV.imagine_pass(w,'pi',rt[0],acts,g1,config)
        reproduced,_=one_pass(w,rt[0],acts,g2,gi,config,head,codes,scroll,enabled=False)
        error=float((reference.float()-reproduced.float()).abs().max());assert error<=.002,error
        assert torch.equal(g1.get_state(),g2.get_state())
        del reference,reproduced;torch.cuda.empty_cache()
        # Validate the reused native M4 risk arrays on a fixed root and tape.
        gp=torch.Generator().manual_seed(20261031)
        plain=DV.imagine(w,'pi',rt[0],acts,4,gp,config)
        ph=health(plain[:,:,63:].float(),hud).reshape(17,4,16)
        pd=(ph<=roothealth[0]-.5).any(-1).float().mean(-1)
        pl=(roothealth[0]-ph).amax(-1).clamp_min(0).mean(-1)
        previous=load(DV.OUT/f'dv16_pi_s{seed}.pt')[0]
        native_hd_equal=torch.equal(pd,previous['HD'])
        native_hl_error=float((pl-previous['HL']).abs().max())
        assert native_hd_equal and native_hl_error<=1e-4,(native_hd_equal,native_hl_error)
        del plain,ph;torch.cuda.empty_cache()
        print(json.dumps(dict(stage='enter_parity',name=name,disabled_max_abs=error,
            native_M4_root0_HD_equal=native_hd_equal,native_M4_root0_HL_max_abs=native_hl_error)),flush=True)
        torch.cuda.reset_peak_memory_stats();g=torch.Generator().manual_seed(20261031);gi=torch.Generator().manual_seed(20261021)
        hs=torch.empty(200,17,4,16);times=[];innovated=0;start=0;t0=time.time()
        partial=OUT/f'{name}_progress.pt'
        if partial.exists():
            state=load(partial);assert state['source_sha256']==pins
            start=state['done'];hs[:start]=state['health'];g.set_state(state['g']);gi.set_state(state['gi']);times=state['times'];innovated=state['innovated']
        for ri in range(start,200):
            r=roots['rows'][ri];acts=torch.stack([torch.cat([r['led'][1:8],torch.tensor([a]),r['rec']]) for a in range(17)])
            torch.cuda.synchronize();tick=time.perf_counter()
            for m in range(4):
                imag,count=one_pass(w,rt[ri],acts,g,gi,config,head,codes,scroll,enabled=True)
                hs[ri,:,m]=health(imag[:,:,63:].float(),hud);innovated+=count
                del imag
            torch.cuda.synchronize();times.append(time.perf_counter()-tick)
            if (ri+1)%10==0 or ri==199:
                tmp=partial.with_suffix('.tmp')
                torch.save(dict(done=ri+1,health=hs[:ri+1],g=g.get_state(),gi=gi.get_state(),times=times,innovated=innovated,source_sha256=pins),tmp);tmp.replace(partial)
                print(json.dumps(dict(stage='enter_rollout',name=name,done=ri+1,total=200,seconds=round(time.time()-t0,1))),flush=True)
        hd=(hs<=roothealth[:,None,None,None]-.5).any(-1).float().mean(-1)
        hl=(roothealth[:,None,None,None]-hs).amax(-1).clamp_min(0).mean(-1)
        summary={};risks={}
        for label,risk in [('HD_M4',hd),('HL_M4',hl),('HD_M1',(hs[:,:,0]<=roothealth[:,None,None]-.5).any(-1).float()),
                           ('HL_M1',(roothealth[:,None,None]-hs[:,:,0]).amax(-1).clamp_min(0))]:
            s,details=summarize(risk,roots);summary[label]=s;risks[label]=dict(risk=risk,choices=details)
        timing=dict(warm_root_seconds_mean=sum(times)/len(times),roots=len(times),M=4,actions=17,horizon=16,
            scope='warm end-to-end rollout incl CPU seen tracking and HUD decoding, excludes load and parity',
            peak_gpu_allocated_GiB=torch.cuda.max_memory_allocated()/2**30,total_seconds=time.time()-t0)
        torch.save(dict(health=hs,root_health=roothealth,risks=risks,summary=summary,timing=timing,innovation_cells=innovated,
            disabled_innovation_parity_max_abs=error,native_M4_root0_HD_equal=native_hd_equal,
            native_M4_root0_HL_max_abs=native_hl_error,source_sha256=pins),dest)
        write(OUT/f'{name}.json',dict(name=name,summary=summary,timing=timing,innovation_cells=innovated,disabled_innovation_parity_max_abs=error,source_sha256=pins))
        for p,digest in pins.items():assert sha(ROOT/p)==digest
        print(json.dumps(dict(stage='enter_complete',name=name,summary=summary,timing=timing)),flush=True)
        del w,head;gc.collect();torch.cuda.empty_cache()

if __name__=='__main__':run()
