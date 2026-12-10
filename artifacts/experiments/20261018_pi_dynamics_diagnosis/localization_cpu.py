"""No new model runs: fresh-history events and an observed-clock control."""
from common import *
from analyse_cpu import event,ratios

def run():
    torch.set_num_threads(4);v=load(BASE/'snap_visible.pt')['visible'];p=load(BASE/'panel.pt');r=load(OUT/'replayed_truth.pt')['facts']
    y=v[...,1512:1516].double()*9;obs=load(OUT/'decoded_actual.pt')['hud'][...,:4].double()
    d=y[:,16:32]-y[:,15:31];known={};clockchecks={}
    for j,nm,field,threshold in [(1,'food','hunger',25),(2,'drink','thirst',20)]:
        m=torch.zeros(200,16,dtype=torch.bool);recon=torch.zeros(200,16,dtype=torch.float64)
        for i in range(200):
            for k in range(16):
                now=15+k;start=now-14
                losses=torch.where((y[i,start+1:now+1,j]-y[i,start:now,j])<=-.5)[0]
                if not len(losses):continue
                last=start+1+int(losses[-1])
                if (p['actions'][i,last:now+1]==5).any()or(p['actions'][i,last:now+1]==6).any()or(v[i,last:now+1,1520]>.5).any()or y[i,now,j]<=0:continue
                m[i,k]=True;recon[i,k]=now-last
        assert torch.equal(recon[m],r[field][:,15:31].double()[m]),nm
        predicted=(recon+1)>threshold
        assert torch.equal(predicted[m],(d[...,j]<=-.5)[m]),nm
        known[nm]=m;clockchecks[nm]=dict(states=int(m.sum()),episodes=int(m.any(-1).sum()),known_phase_drop_states=int((m&(d[...,j]<=-.5)).sum()),
            all_drop_states=int((d[...,j]<=-.5).sum()),reconstructed_phase_exact=True,visible_rule_predicts_next_drop_exact=True)
    result={};raw={};paths=[HERE/'PROTOCOL.md',HERE/'LOCALIZATION_AMENDMENT.md',HERE/'common.py',HERE/'analyse_cpu.py',Path(__file__),BASE/'panel.pt',BASE/'snap_visible.pt',OUT/'replayed_truth.pt',OUT/'decoded_actual.pt']
    for name in NAMES:
        f=OLD/f'matched_{name}.pt';paths.append(f);z=load(f)['arms'];result[name]={};raw[name]={}
        for stage in ('teacher','recursive'):
            x=z[stage]['hud'].double();M=x.shape[1]
            prev=obs[:,:-1,None].transpose(1,2)if stage=='teacher'else torch.cat([obs[:,None,:1].expand(-1,M,-1,-1),x[:,:,:-1]],2)
            xd=x-prev;rows={}
            for j,nm in enumerate(COUNTERS[:4]):
                pp=(xd[...,j]<=-.5).double().mean(1);yy=d[...,j]<=-.5
                rows[nm]=dict(all=event(pp,yy),positive_support_episodes=int(yy.any(-1).sum()),
                    recall=ratios((pp*yy).sum(-1),yy.sum(-1)),actual_state_reader=event((obs[:,1:,j]-obs[:,:-1,j]<=-.5).double(),yy))
                raw[name][stage+'/'+nm+'_drop_Brier']=(pp-yy.double()).square().mean(-1)
                if nm in known:
                    mask=known[nm];rows[nm]['phase_known']=event(pp[mask],yy[mask])
                    rows[nm]['phase_known']['recall']=ratios((pp*yy*mask).sum(-1),(yy&mask).sum(-1))
            result[name][stage]=rows
    write(OUT/'localization.json',dict(complete=True,clock_checks=clockchecks,summary=result,source_sha256=pins(paths)))
    save(OUT/'localization_per_root.pt',dict(values=raw,clock_masks=known,source_sha256=pins(paths)))
    print(json.dumps(dict(complete=True,clock_checks=clockchecks)),flush=True)
if __name__=='__main__':run()
