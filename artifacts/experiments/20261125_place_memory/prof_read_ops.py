"""The read's GPU time by operation (11-25, engineering; no result): 16 lanes x 400 panel frames with the sense, record
functions around the read's stages."""
import importlib, json

import torch
from torch.profiler import profile, ProfilerActivity

PL = importlib.import_module("artifacts.experiments.20261125_place_memory.place")

if __name__ == "__main__":
    parts = PL.load()
    eps = []
    for r in torch.load(PL.LM.DATA / "tokens_panel.pt")[:16]:
        T = min(r["T"], 400)
        eps.append({k: (x[:T + 1] if torch.is_tensor(x) and len(x) == r["T"] + 1 else x) for k, x in r.items()} | {"T": T})
    hook = lambda mem, tt, x, active: mem.read(tt, x)
    PL.run_lanes(parts, eps[:2], hook=hook)
    steps = max(e["T"] for e in eps) + 1
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        PL.run_lanes(parts, eps, hook=hook); torch.cuda.synchronize()
    k = sorted([e for e in prof.key_averages() if e.device_type == torch.autograd.DeviceType.CUDA], key=lambda e: -e.self_device_time_total)
    rows = [(e.key[:90], round(e.self_device_time_total / 1000 / steps, 3), round(e.count / steps, 1)) for e in k[:18]]
    print(json.dumps(rows, indent=0))
