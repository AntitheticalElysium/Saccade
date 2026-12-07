"""Isolate the head in the same 16-stream float scoring shape as the eye graph."""
from importlib import import_module
import json
from pathlib import Path
from statistics import median

import torch

from saccade import gaze_rollout as GR

LOOK=import_module("artifacts.experiments.20261207_ap1p4_joint_look.look").LookHead


@torch.inference_mode()
def main():
    torch.manual_seed(707)
    sample=torch.randn(16,49,512,device="cuda")
    mean,std=torch.zeros(512,device="cuda"),torch.ones(512,device="cuda")
    temperature,share=(torch.tensor(value,device="cuda") for value in (.125,.8))
    report={}
    for name,kind in (("window",GR.Head),("look_token",LOOK)):
        head=kind(512).cuda().eval()
        stream=torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(4):
                GR.probabilities(head,sample,mean,std,temperature,share)
        torch.cuda.current_stream().wait_stream(stream)
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            prediction=GR.probabilities(head,sample,mean,std,temperature,share)
        times=[]
        for _ in range(5):
            begin=torch.cuda.Event(enable_timing=True); end=torch.cuda.Event(enable_timing=True)
            begin.record()
            for _ in range(500):
                graph.replay()
            end.record(); end.synchronize()
            times.append(begin.elapsed_time(end)*2)
        torch.testing.assert_close(prediction.sum(-1),torch.ones(16,device="cuda"))
        report[name]=dict(median_us_per_frame=median(times),samples=times,
                          parameters=sum(x.numel() for x in head.parameters()))
    (Path(__file__).resolve().parent/"run"/"head_cost.json").write_text(json.dumps(report,indent=2))


if __name__=="__main__":
    main()
