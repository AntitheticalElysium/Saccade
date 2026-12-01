"""World-T3's eight per-layer memories at AP1's 32 streams timed as one batched state ([8 x 32] lanes): the same
operations as t3_memory.cost, one kernel per operation instead of one per layer (optimised by default)."""
import importlib, json, time
from pathlib import Path
import torch
T = importlib.import_module("artifacts.experiments.20261128_memory_fit.t3_memory")
DEV, LAYERS, out = T.DEV, T.LAYERS, []
for unit, r in (("view", 1), ("block", 9)):
    for D in (256, 512, 1024):
        for dv in (256, 1024):
            state = LAYERS * 32 * (D * D + dv * D) * 4 / 2 ** 30
            streams = 32 if state < 2.0 else 8
            torch.cuda.empty_cache()
            m = T.T3Memory(LAYERS * streams, D, 64, dv, torch.float32, True)
            ks = [torch.randn(LAYERS * streams, r, 64, device=DEV) for _ in range(8)]
            V = torch.randn(LAYERS * streams, r, dv, device=DEV)
            for i in range(2):
                Phi = m.phi(ks[i]); m.write(Phi, V); m.read(Phi)
            torch.cuda.synchronize(); t0 = time.perf_counter()
            n = 24
            for i in range(n):
                Phi = m.phi(ks[i % 8]); m.write(Phi, V); m.read(Phi)
            torch.cuda.synchronize()
            ms = 1e3 * (time.perf_counter() - t0) / n / streams
            out.append({"unit": unit, "D": D, "dv": dv, "layers": LAYERS, "timed_streams": streams, "ms_per_stream_frame": ms,
                        "h_per_P1_pass": ms * 25.6e6 / 3.6e6, "state_gib_at_32_streams": state})
            print(out[-1], flush=True)
            del m, ks, V
Path(__file__).with_name("t3_cost_batched.json").write_text(json.dumps(out, indent=1))
