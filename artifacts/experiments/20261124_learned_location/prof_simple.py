"""Cost of the memory with steps 4-6 off (recognition, trust, repair; tracking idle since the sense is always present,
as in real Classic) against the current full step, same 16 lanes x 401 frames (11-25, engineering)."""
import importlib, json, time, numpy as np, torch
from torch.profiler import profile, ProfilerActivity
L = importlib.import_module("artifacts.experiments.20261124_learned_location.location")
BT = importlib.import_module("artifacts.experiments.20261124_learned_location.batch")
parts = L.load()
eps = []
for r in torch.load(L.LM.DATA / "tokens_panel.pt")[:16]:
    T = min(r["T"], 400)
    eps.append({k: (x[:T + 1] if torch.is_tensor(x) and len(x) == r["T"] + 1 else x) for k, x in r.items()} | {"T": T})
rng = np.random.default_rng(7); masks = [L.outage_mask(e["T"], rng) for e in eps]
hook = lambda mem, tt, x, active: mem.read(tt, x)
BT.run_lanes(parts, eps[:2], "full", masks[:2], hook=hook)
steps = max(e["T"] for e in eps) + 1
out = {}
for name, mode, mk in (("full_with_outages", "full", masks), ("simple_sense_always", "none", None)):
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        torch.cuda.synchronize(); t0 = time.time()
        BT.run_lanes(parts, eps, mode, mk, hook=hook)
        torch.cuda.synchronize(); wall = time.time() - t0
    k = [e for e in prof.key_averages() if e.device_type == torch.autograd.DeviceType.CUDA]
    out[name] = {"wall_ms_per_step_profiled": round(1000 * wall / steps, 2), "gpu_busy_ms": round(sum(e.self_device_time_total for e in k) / 1000 / steps, 2),
                 "kernels_per_step": round(sum(e.count for e in k) / steps, 1)}
    torch.cuda.synchronize(); t0 = time.time()
    BT.run_lanes(parts, eps, mode, mk, hook=hook)
    torch.cuda.synchronize(); out[name]["wall_ms_per_step"] = round(1000 * (time.time() - t0) / steps, 2)
print(json.dumps(out, indent=1))
