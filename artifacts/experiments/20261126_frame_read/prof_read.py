"""Engineering (no result): where the frame read's time goes inside the denoiser, at P1's 64-step micro-batch (8 streams x
72 frames, 8 frames fetched in training), forward and backward with the tile recompute, bf16 autocast. Times each stage
of read_one alone with CUDA events (medians of 10).

    MAMBA_DETERMINISTIC=1 LOC_DEVICE=cuda JAX_PLATFORMS=cpu PYTHONPATH=$PWD .venv/bin/python \
        artifacts/experiments/20261126_frame_read/prof_read.py
"""
import importlib, json, sys

import numpy as np
import torch

W = importlib.import_module("artifacts.experiments.20261126_frame_read.world")
FR, PL, S2 = W.FR, W.PL, W.S2
DEV, MAP, PH = W.DEV, W.MAP, W.PH


def timed(fn, n=10):
    ts = []
    for _ in range(n + 2):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record(); fn(); b.record(); torch.cuda.synchronize()
        ts.append(a.elapsed_time(b))
    return float(np.median(ts[2:]))


def main():
    model, cfg = S2.AI.load(S2.P15)
    parts = PL.load()
    den = model.denoiser
    W.install(den, parts, W.belief_dim(cfg))
    for p in den.parameters():
        p.requires_grad_(True)
    b, T = (int(x) for x in (sys.argv[1:3] if len(sys.argv) > 2 else (8, 72)))
    K, nW = 8, FR.relations(parts)["nW"]
    g = torch.Generator(device=DEV).manual_seed(0)
    pin = {"content": torch.randn(b, T, K, nW, FR.CONTENT, device=DEV, generator=g).half(), "fth": torch.randn(b, T, K, PH, device=DEV, generator=g) * 50,
           "facts": torch.rand(b, T, K, FR.NF, device=DEV, generator=g), "kok": torch.ones(b, T, K, nW, dtype=torch.bool, device=DEV),
           "xq": torch.randn(b, T, PH, device=DEV, generator=g) * 50, "belief": torch.randn(b, T, 1024, device=DEV, generator=g).half(),
           "fok": torch.ones(b, T, K, dtype=torch.bool, device=DEV)}
    cell = torch.randn(b, T, MAP, den.W, device=DEV, generator=g, requires_grad=True)
    res = {}
    with torch.autocast("cuda", dtype=torch.bfloat16):
        def fwd_bwd(explicit):
            den.mem_explicit = explicit
            outs = []
            for a in range(0, T, W.TILE):
                p_ = {k: v[:, a:a + W.TILE] for k, v in pin.items()}
                outs.append(torch.utils.checkpoint.checkpoint(den.read_out, cell[:, a:a + W.TILE], p_, use_reentrant=False))
            torch.cat(outs, 1).float().square().sum().backward()

        def fwd(explicit):
            den.mem_explicit = explicit
            with torch.no_grad():
                for a in range(0, T, W.TILE):
                    den.read_out(cell[:, a:a + W.TILE], {k: v[:, a:a + W.TILE] for k, v in pin.items()})
        for name, ex in (("fused", False), ("explicit", True)):
            res[name] = {"forward_ms": timed(lambda: fwd(ex)), "forward_backward_ms": timed(lambda: fwd_bwd(ex))}
        den.mem_explicit = False
        # the stages alone, forward, one tile
        p_ = {k: v[:, :W.TILE] for k, v in pin.items()}
        c_ = cell[:, :W.TILE].detach()
        with torch.no_grad():
            res["stages_one_tile_forward_ms"] = {
                "score": timed(lambda: den.mem_score(p_["facts"], p_["belief"])),
                "kv_mlp": timed(lambda: den.mem_kv(p_["content"].to(torch.bfloat16))),
                "rotations": timed(lambda: (den.mem_rel(p_["fth"].float()[..., None, :] + den.mem_psi[den.mem_cells]).cos())),
                "whole_read": timed(lambda: den.read_out(c_, p_))}
    res["peak_GiB"] = torch.cuda.max_memory_allocated() / 2 ** 30
    print(json.dumps(res, indent=1))
    (W.HERE / f"prof_read_{b}x{T}.json").write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
