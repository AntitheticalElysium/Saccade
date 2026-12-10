"""Time processing a selected crop, every tile, and the pre-crop eye on the same 16 images."""
import argparse
from importlib import import_module
import json
import time
import numpy as np
import torch
from saccade import chooser as C, data as D, model as M, gaze_rollout as GR
from .fork import E, OUT


@torch.no_grad()
def run(device):
    torch.set_num_threads(2)
    cfg,m=E.load_world(device)
    if device.type=="cuda":
        from .speed import install
        install()
        cache=import_module("artifacts.experiments.20261208_ap1_speed_eye.fast").EyeWeights(m)
        cache.refresh()
        m=cache.model
    episodes=D.load_split(cfg)["dev"][:16]
    requests=[[(i,i+1,32,4,4)] for i in range(16)]
    frames=torch.as_tensor(D.gather(episodes,requests)["frames"],device=device)[:,0]
    pos=torch.tensor([[4,4]],device=device).expand(16,-1)
    images=frames.reshape(16,3,21,3,21,3).permute(0,1,3,2,4,5).reshape(16*9,21,21,3)
    state=E.load(OUT/"fixed80"/"final.pt")
    head=E.ARM.LookHead(2*m.denoiser.W).to(device).eval();head.load_state_dict(state["candidate"])
    mean,std=(state[k].to(device) for k in ("mean","std"))
    roll=GR.Rollout(m,head,mean,std,torch.tensor(.125,device=device),torch.ones(16,1,device=device),1,device.type=="cuda")
    with torch.autocast(device.type,torch.bfloat16,enabled=device.type=="cuda",cache_enabled=False):
        coarse,light=m.perception.periphery(frames[:,None])
        record=m.record.zero(16,device)[:,None]
        key=torch.full((16,1),M.shortcut_code(7,3,8),device=device,dtype=torch.long)
        action=torch.zeros_like(key)
        belief=m.belief.memory(torch.zeros(16,1,cfg["belief"]["width"],device=device))
        def prelook():
            base=GR.physical_base(m.denoiser,coarse,light,record,key,action)
            feat=GR.take_windows(GR.current_tokens(m.denoiser,base,belief,roll.rotary),roll.windows)
            with torch.autocast(device.type,enabled=False):
                return GR.probabilities(head,feat,mean,std,roll.temperature,roll.mixture)
        methods={"crop_and_encode_9":lambda:m.perception.sharp(M.crop(frames,pos)),
                 "nine_tiled_crops_81":lambda:m.perception.sharp(images),
                 "whole_frame_81":lambda:m.perception.sharp(frames),"prelook_coarse_blocks_head":prelook}
        out={}
        for name,fn in methods.items():
            for _ in range(4):
                val=fn()
            if device.type=="cuda":
                torch.cuda.synchronize()
                graph=torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    val=fn()
                chosen=graph.replay
                sync=torch.cuda.synchronize
                iters=25
            else:
                chosen=fn; sync=lambda:None; iters=4
            times=[]
            for _ in range(6):
                sync()
                start=time.perf_counter()
                for _ in range(iters):
                    chosen()
                sync()
                times.append(1000*(time.perf_counter()-start)/iters)
            assert torch.isfinite(val).all()
            out[name]={"ms":times,"median":float(np.median(times)),"returned":list(val.shape)}
    (OUT/f"eye_sensor_cost_{device.type}.json").write_text(json.dumps(out,indent=2)+"\n")
    print({k:round(v["median"],3) for k,v in out.items()},flush=True)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("device",choices=("cpu","cuda"))
    run(torch.device(parser.parse_args().device))
