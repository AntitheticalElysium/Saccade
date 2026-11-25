"""Where the simplified memory's time goes (11-25, engineering; no result): wall time, GPU-busy time and kernel launches
per batched step of 16 lanes x 400 panel frames with the sense, for move + remember and for move + recall + remember."""
import importlib, json, sys, time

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
    out = {}
    for name, h in (("move_remember", None), ("move_recall_remember", hook)):
        torch.cuda.synchronize(); t0 = time.time(); PL.run_lanes(parts, eps, hook=h); torch.cuda.synchronize()
        wall = 1000 * (time.time() - t0) / steps
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            PL.run_lanes(parts, eps, hook=h); torch.cuda.synchronize()
        k = [e for e in prof.key_averages() if e.device_type == torch.autograd.DeviceType.CUDA]
        out[name] = {"wall_ms": round(wall, 2), "gpu_busy_ms": round(sum(e.self_device_time_total for e in k) / 1000 / steps, 2),
                     "kernels": round(sum(e.count for e in k) / steps, 1)}
    print(json.dumps(out), flush=True)
    (PL.HERE / "prof_memory.json").write_text(json.dumps(out, indent=1) + "\n")
