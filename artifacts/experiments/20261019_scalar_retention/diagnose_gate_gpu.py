"""Inference only: does feature reproduction change the registered history gate?"""
from common import *
DEST=OUT/'gate_diagnosis_02'
def run():
    settings();start=time.monotonic();assert torch.cuda.is_available()
    def cap():assert time.monotonic()-start<=120,'Registered120s diagnosis cap reached; stop without extension'
    data=load(OUT/'targets.pt');c=load(OUT/'reference/calibration.pt');rr=torch.where(c['cal'])[0];n=len(rr)
    old={};new={};source=pins([Path(__file__),HERE/'GATE_DIAGNOSIS_02.md',HERE/'common.py',OUT/'targets.pt',OUT/'reference/calibration.pt',*PARENTS.values()])
    for seed in (1,2):
        m=world(seed).cuda().eval()
        for condition in ('full','latest'):
            old[seed,condition]=load(OUT/f'reference/belief_s{seed}_{condition}.pt')
            bbs=[];hhs=[]
            # Reproduce exact original global B16 extraction batches, select CAL queries only.
            with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
                for lo in range(0,512*17,16):
                    ii=torch.arange(lo,min(lo+16,512*17));r=ii//17;aa=ii%17;mask=c['cal'][r]
                    if not mask.any():continue
                    cap();b,h=belief(m,data['context'][r].cuda().float(),data['past'][r].cuda(),aa.cuda(),repeat=condition=='latest')
                    bbs.append(b[mask].half().cpu());hhs.append(h[mask].half().cpu())
            new[seed,condition]=dict(b=torch.cat(bbs).reshape(n,17,81,256),h=torch.cat(hhs).reshape(n,17,256))
            log(stage='diagnosis_inference',seed=seed,condition=condition,seconds=time.monotonic()-start)
        del m;torch.cuda.empty_cache()
    def inputs(ri,aa,condition,fresh):
        ids=rr[ri];z=data['context'][ids].float();past=data['past'][ids]
        if condition=='latest':z=z[:,-1:].expand(-1,15,-1,-1);past=torch.zeros_like(past)
        local=z.transpose(1,2).flatten(2);parts=[local,local[:,PARTNER]]
        for seed in (1,2):
            z=(new if fresh else old)[seed,condition];index=ri if fresh else ids;b=z['b'][index,aa].float();h=z['h'][index,aa].float()
            parts.extend([b,b[:,PARTNER],h[:,None].expand(-1,81,-1)])
        ac=torch.cat((past,aa[:,None],data['tail'][ids]),-1)
        parts.append((17**.5)*F.one_hot(ac,17).float().flatten(1)[:,None].expand(-1,81,-1))
        x=torch.cat(parts,-1).cuda();return F.layer_norm(x,(x.shape[-1],))
    predictions={};perturb={}
    for condition in ('full','latest'):
        cp=load(OUT/f'reference/model_{condition}_fold3.pt');m=FutureHead(cp['dim']).cuda().eval();m.load_state_dict(cp['model'])
        for fresh in (False,True):
            pieces=[]
            with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
                for i0 in torch.arange(n).split(2):
                    cap();ri=i0.repeat_interleave(17);aa=torch.arange(17).repeat(len(i0));ids=rr[ri]
                    p=data['copy'][ids].float().cuda()+m(inputs(ri,aa,condition,fresh)).float()
                    pieces.append(p.cpu().half().reshape(len(i0),17,5,81,48))
            predictions[condition,fresh]=torch.cat(pieces)
        p=predictions[condition,False].float();q=predictions[condition,True].float();saved=c['pred_'+condition][rr].float()
        perturb[condition]=dict(head_reproduction_rms=float((p-saved).square().mean().sqrt()),head_reproduction_maxabs=float((p-saved).abs().max()),
            new_feature_effect_rms=float((q-p).square().mean().sqrt()),new_feature_effect_maxabs=float((q-p).abs().max()))
        del m;torch.cuda.empty_cache()
    groups={}
    for i,r in enumerate(rr.tolist()):groups.setdefault(data['roots'][r]['episode_id'],[]).append(i)
    results={};y=data['y'][rr].float();V=data['V']
    for name,pp,qq in [('saved',c['pred_full'][rr].float(),c['pred_latest'][rr].float()),
        ('reproduced_head_original_features',predictions['full',False].float(),predictions['latest',False].float()),
        ('refreshed_features',predictions['full',True].float(),predictions['latest',True].float())]:
        diff=(((qq-y).square()-(pp-y).square())/V)[:,:, [1,3,4]].mean((1,2,3,4))
        e=torch.stack([diff[ix].mean() for ix in groups.values()]);results[name]=bootstrap_mean(e.numpy())
    result=dict(scope='No fitting; original head weights and same CAL episodes; original gate not amended',
        history_gains=results,prediction_perturbation=perturb,seconds=time.monotonic()-start,source_sha256=source)
    cap();write(DEST/'numerical_effect.json',result);save(DEST/'refreshed_cal_predictions.pt',dict(predictions=predictions,root_indices=rr,source_sha256=source))
    log(stage='diagnosis_complete',history_gains=results,perturbation=perturb,seconds=result['seconds'])
if __name__=='__main__':run()
