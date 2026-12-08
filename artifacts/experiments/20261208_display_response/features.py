"""Represent interactions using the location distributions of the fitted readers."""
from .phase import archive, T, OUT
import numpy as np
import torch
from torch import nn


def spatial_features(player,ghosts):
    logits,offsets=player
    gl,go,fright,_=ghosts
    logits=torch.cat([logits[:,None],gl],dim=1).softmax(-1)
    uv=torch.cat([offsets[:,None],go],dim=1)
    q,idx=logits[...,:81].max(-1)
    pos=uv.gather(-2,idx[...,None,None].expand(-1,-1,1,2)).squeeze(-2)
    pos=32*(pos+torch.stack([idx%9,idx//9],-1))
    gap=pos[:,1:]-pos[:,:1]
    length=gap.norm(dim=-1,keepdim=True)
    scale=torch.log1p(length)
    direction=gap/length.clamp_min(1.)
    per_pair=torch.cat([direction,scale,q[:,1:,None],logits[:,1:,-1:]],-1)
    context=torch.stack([q[:,0],logits[:,0,-1],fright.flatten(1).amax(-1).sigmoid()],-1)
    return torch.cat([per_pair,context[:,None].expand(-1,4,-1)],-1), pos


@torch.inference_mode()
def features(reader,p,device):
    values=[]; positions=[]
    for x in p.split(256):
        x=x.to(device).float()
        z,xy=spatial_features(reader.player(x),reader.ghosts(x))
        values.append(z.cpu()); positions.append(xy.cpu())
    return torch.cat(values),torch.cat(positions)


def main():
    torch.set_num_threads(2)
    reader=T.PLAY.load_reader(T.READER)
    device=torch.device("cuda")
    reader.player.to(device)
    reader.ghosts.to(device)
    for name in ("train","dev"):
        p,y,offset=archive(name)
        feats,xy=features(reader,p,device)
        torch.save(dict(pair=feats,xy=xy,phase=y,offsets=torch.from_numpy(offset)),OUT/f"relative_{name}.pt")
        print(name,len(y),flush=True)
    for path in sorted(OUT.glob("site*.npz")):
        s=np.load(path)
        p=torch.from_numpy(np.concatenate([s["factual"][:20],s["predicted"]]))
        feats,xy=features(reader,p,device)
        torch.save(dict(pair=feats,xy=xy),path.with_suffix(".pt"))
    for k in range(10):
        data=np.load(T.OUT/f"tape{k}.npz")
        p=torch.from_numpy(np.concatenate([data["initial"].reshape(1,81,16),data["p"]]))
        feats,xy=features(reader,p,device)
        torch.save(dict(pair=feats,xy=xy),OUT/f"long{k}.pt")


if __name__=="__main__":
    main()
