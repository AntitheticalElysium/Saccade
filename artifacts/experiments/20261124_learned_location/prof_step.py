"""Cost profiling, 11-25 (engineering; no result). Run from the repository root with PYTHONPATH=$PWD, LOC_DEVICE=cuda.
Where the location memory's time goes (11-25, engineering; no result). 16 lanes of panel episodes with the training
outages, as batch.profile. (1) Wall time per batched step, GPU kernel time, kernel launches and host syncs (torch
profiler). (2) Per-method time with a sync around each call (attribution; adds syncs)."""
import importlib, json, time, sys
import numpy as np, torch
from torch.profiler import profile, ProfilerActivity

LOC = importlib.import_module("artifacts.experiments.20261124_learned_location.location")
BT = importlib.import_module("artifacts.experiments.20261124_learned_location.batch")
parts = LOC.load()
eps = []
for r in torch.load(LOC.LM.DATA / "tokens_panel.pt")[:16]:
    T = min(r["T"], 400)
    eps.append({k: (x[:T + 1] if torch.is_tensor(x) and len(x) == r["T"] + 1 else x) for k, x in r.items()} | {"T": T})
rng = np.random.default_rng(7)
masks = [LOC.outage_mask(e["T"], rng) for e in eps]
read_hook = lambda mem, tt, x, active: mem.read(tt, x)
BT.run_lanes(parts, eps[:2], "full", masks[:2], hook=read_hook)              # warm-up
steps = max(e["T"] for e in eps) + 1
res = {"lanes": 16, "steps": steps}

# (1) unperturbed wall time, with and without the read
for name, hook in (("step_only", None), ("step_and_read", read_hook)):
    torch.cuda.synchronize(); t0 = time.time()
    BT.run_lanes(parts, eps, "full", masks, hook=hook)
    torch.cuda.synchronize(); res[f"ms_per_batched_step_{name}"] = 1000 * (time.time() - t0) / steps

# (1b) profiler on 120 steps of the full step + read
sub = [{k: (x[:121] if torch.is_tensor(x) and len(x) == e["T"] + 1 else x) for k, x in e.items()} | {"T": 120} for e in eps]
with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
    BT.run_lanes(parts, sub, "full", [m[:121] for m in masks], hook=read_hook)
ev = prof.key_averages()
launch = sum(e.count for e in ev if e.key in ("cudaLaunchKernel", "cuLaunchKernel", "cudaLaunchKernelExC"))
syncs = sum(e.count for e in ev if e.key in ("cudaStreamSynchronize", "cudaDeviceSynchronize", "cudaEventSynchronize"))
d2h = sum(e.count for e in ev if e.key == "Memcpy DtoH (Device -> Pinned)" or e.key == "Memcpy DtoH (Device -> Pageable)")
gpu_us = sum(e.self_device_time_total for e in ev if e.device_type == torch.autograd.DeviceType.CUDA)
res.update({"kernel_launches_per_step": launch / 121, "host_syncs_per_step": syncs / 121, "dtoh_copies_per_step": d2h / 121,
            "gpu_busy_ms_per_step": gpu_us / 1000 / 121})
res["top_cuda_ops"] = [(e.key[:60], round(e.self_device_time_total / 1000 / 121, 3)) for e in
                       sorted([e for e in ev if e.device_type == torch.autograd.DeviceType.CUDA], key=lambda e: -e.self_device_time_total)[:12]]

# (2) attribution by method (each call synchronised)
acc = {}
names = ("predict", "track", "propose", "forward", "reverse", "commit", "step", "read")
orig = {n: getattr(BT.BatchMemory, n) for n in names}
def wrap(n):
    f = orig[n]
    def g(self, *a, **k):
        torch.cuda.synchronize(); t0 = time.perf_counter(); out = f(self, *a, **k); torch.cuda.synchronize()
        acc[n] = acc.get(n, 0) + time.perf_counter() - t0; return out
    return g
for n in names:
    setattr(BT.BatchMemory, n, wrap(n))
torch.cuda.synchronize(); t0 = time.time()
BT.run_lanes(parts, eps, "full", masks, hook=read_hook)
torch.cuda.synchronize(); res["ms_per_step_with_syncs"] = 1000 * (time.time() - t0) / steps
res["ms_per_step_by_method"] = {n: round(1000 * v / steps, 3) for n, v in acc.items()}   # nested: step contains track..commit
for n in names:
    setattr(BT.BatchMemory, n, orig[n])
print(json.dumps(res, indent=1))
