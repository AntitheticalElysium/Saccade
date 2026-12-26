"""No side effects in the production trainer. Use the pinned isolated AP1 code."""

from pathlib import Path
import sys, json
import numpy as np

X = Path(__file__).resolve().parent
Z = X.parent / "20261227_ap1_shared"
sys.path.insert(0, str(Z))
import base as B
from base import M, TR, MO, D, BASE, torch, install
import measurements as bench
from unittest.mock import patch

assert not B.MAZE and bench.TR is TR
MODE = json.loads((Z / "decision.json").read_text())["settings"]


def save(file, table):
    p = X / (file + ".json")
    q = p.with_suffix(".part")
    q.write_text(json.dumps(table, indent=1, allow_nan=False, default=lambda x: x.tolist()) + "\n")
    q.replace(p)


def load(k=10, device="cuda"):
    if device == "cuda":
        assert k == 10 and (BASE / "ckpt_10.pt").samefile(BASE / "latest.pt")
        TR.pin_kernels()
        torch.cuda.set_per_process_memory_fraction(0.853)
    ck = torch.load(BASE / f"ckpt_{k:02d}.pt", mmap=True, map_location="cpu", weights_only=False)
    cfg = ck["cfg"]
    assert cfg == B.configuration(MODE)
    m = M.M0(cfg).eval().requires_grad_(False)
    m.load_state_dict(ck["model"])
    m = m.to(device)
    if device == "cpu":
        import forecast, spatial_read

        p, _ = forecast.setup("new", k)
        spatial_read.install_reference(p)
        m.denoiser.record_read.register_forward_pre_hook(lambda module, args: (args[0].float(),))
    return m, cfg, ck


__all__ = [
    "M",
    "TR",
    "MO",
    "D",
    "BASE",
    "torch",
    "install",
    "bench",
    "patch",
    "np",
    "X",
    "B",
    "MODE",
    "Z",
    "save",
    "load",
]
