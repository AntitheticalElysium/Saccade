"""Independent TRAIN segments for more contact, close-call and frightened examples."""
import numpy as np
import torch
from saccade import data as D
from .features import features
from .samples import T,OUT

@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    reader=T.PLAY.load_reader(T.READER)
    encoder,cfg=T.PLAY.REFIT.frozen_encoder(T.CKPT)
    device=torch.device("cuda")
    reader.player.to(device)
    reader.ghosts.to(device)
    encoder.to(device)
    eps=D.load_split(cfg)["train"]
    rng=np.random.default_rng(707)
    roots=[];counts={}
    for i,ep in enumerate(eps):
        f=D.episode_fields(ep)
        if f["stratum"]!="complete": continue
        phase=f["game_state"].numpy()
        reward=np.r_[0,np.asarray(f["rewards"])]
        active=phase==0
        last=np.r_[False,active[:-1]]
        for kind,mask,n in (("death",last&(phase==2),3),("active",last&active,1),
                            ("fright",last&active&np.isin(reward,[200,400,800,1600]),2),
                            ("ready",(phase==1)&np.r_[False,phase[:-1]==2],1)):
            times=np.flatnonzero(mask)
            times=times[(times>=14)&(times+5<len(phase))]
            for tick in rng.permutation(times)[:n]:
                roots.append((i,int(tick)-14,kind))
                counts[kind]=counts.get(kind,0)+1
    print("events",counts,flush=True)
    for start in range(0,len(roots),400):
        file=OUT/f"train-{start:05d}.pt"
        if file.exists(): continue
        all_p=[]; pair=[]; y=[]
        group=roots[start:start+400]
        for j in range(0,len(group),6):
            rows=group[j:j+6]
            rgb=np.concatenate([D.frames_of(eps[i],t,t+19) for i,t,_ in rows])
            labels=np.concatenate([D.episode_fields(eps[i])["game_state"][t:t+20].numpy() for i,t,_ in rows])
            tokens=torch.cat([encoder.periphery(z.to(device))[0] for z in torch.from_numpy(rgb).split(32)])
            feat,_=features(reader,tokens,device)
            all_p.append(tokens.half().cpu()); pair.append(feat); y.append(torch.from_numpy(labels))
        torch.save(dict(p=torch.cat(all_p),pair=torch.cat(pair),phase=torch.cat(y),roots=group),file)
        print("saved",start+len(group),len(roots),flush=True)

if __name__=="__main__":
    main()
