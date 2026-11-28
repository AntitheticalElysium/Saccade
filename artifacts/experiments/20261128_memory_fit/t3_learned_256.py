"""World-T3's learned parts trained through the update at D = 256 (views, 8 layers, 16 streams): the write weight
alone, and the key projection W1 with the weight (the keys then need gradients, so each write's state is kept)."""
import importlib, json, time
from pathlib import Path
import torch
from torch.nn import functional as F
T = importlib.import_module("artifacts.experiments.20261128_memory_fit.t3_memory")
DEV, LAYERS, out = T.DEV, T.LAYERS, []
for keys, chunk in ((False, 32), (False, 64), (True, 8), (True, 32), (True, 64)):
    D, dv, lanes = 256, 256, 16
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(); base = torch.cuda.memory_allocated()
    try:
        m = T.T3Memory(LAYERS * lanes, D, 64, dv, torch.float32, True)
        m.W1.requires_grad_(keys)
        head = torch.nn.Linear(dv, 1).to(DEV)
        V = torch.randn(chunk, LAYERS * lanes, 1, dv, device=DEV)
        ks = torch.randn(chunk, LAYERS * lanes, 1, 64, device=DEV)
        torch.cuda.synchronize(); t0 = time.perf_counter()
        loss = 0
        for t in range(chunk):
            w = F.softplus(head(V[t]))[..., 0] + 1e-3
            Phi = m.phi(ks[t])
            loss = loss + m.read(Phi).square().mean()
            m.write(Phi, V[t], w)
        loss.backward(); torch.cuda.synchronize()
        ms = 1e3 * (time.perf_counter() - t0) / (lanes * chunk)
        row = {"learned": "keys+weight" if keys else "weight", "D": D, "dv": dv, "layers": LAYERS, "streams": lanes, "chunk": chunk,
               "ms_per_stream_frame": ms, "h_per_P1_pass": ms * 25.6e6 / 3.6e6, "peak_gib": (torch.cuda.max_memory_allocated() - base) / 2 ** 30}
    except torch.OutOfMemoryError:
        row = {"learned": "keys+weight" if keys else "weight", "D": D, "chunk": chunk, "oom": True}
    out.append(row); print(row, flush=True)
    m = head = V = ks = loss = None
Path(__file__).with_name("t3_learned_256.json").write_text(json.dumps(out, indent=1))
