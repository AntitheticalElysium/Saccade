"""Independent CPU cache/launcher contract checks; no Mamba training or CUDA use."""
import copy
import hashlib
import importlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import torch

from saccade import model as M, train as TR

HERE = Path(__file__).resolve().parent
FILES = ["saccade/model.py", "saccade/train.py", "saccade/eval/s1.py", "saccade/tests/test_m0.py", "saccade/m0.yaml",
         "artifacts/experiments/20261101_p1f15/train_p1f15.py", "artifacts/experiments/20261101_p1f15/checks.py",
         "artifacts/experiments/20261101_p1f15/PLAN.md"]


def compare_grads(a, b):
    assert a.keys() == b.keys()
    diff = {n: float((a[n] - b[n]).abs().max()) for n in a}
    rel = (sum(float((a[n].double() - b[n].double()).square().sum()) for n in a) /
           max(sum(float(b[n].double().square().sum()) for n in b), 1e-30)) ** .5
    assert max(diff.values()) < 3e-6 and rel < 3e-5, (max(diff.values()), rel)
    return {"max_abs": max(diff.values()), "relative_l2": rel, "keys": len(a)}


def main():
    torch.set_num_threads(2)
    torch.manual_seed(29)
    sources = {p: hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in FILES}
    out = {"scope": "CPU mechanical checks, not a learned-model experiment", "sources": sources,
           "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()}
    cfg = TR.load_cfg()
    cfg["denoiser"]["factorised"] = True
    cfg["edm"]["sampler"]["glimpse_conditioning_sigma"] = .1
    old_src = subprocess.check_output(["git", "show", "a4f2c2a2:saccade/model.py"], text=True)
    out["uncached_source_sha256"] = hashlib.sha256(old_src.encode()).hexdigest()
    with tempfile.TemporaryDirectory(prefix="p1f15_review_") as td:
        f = Path(td) / "old_model.py"; f.write_text(old_src)
        spec = importlib.util.spec_from_file_location("p1f15_uncached", f)
        old = importlib.util.module_from_spec(spec); sys.modules[spec.name] = old; spec.loader.exec_module(old)
        den = M.Denoiser(cfg).eval()
        for block in den.blocks:
            torch.nn.init.normal_(block.mod.weight, std=.02)
        torch.nn.init.normal_(den.final_mod.weight, std=.02)
        for head in den.out:
            torch.nn.init.normal_(head.weight, std=.02)
        ref = old.Denoiser(cfg).eval(); ref.load_state_dict(den.state_dict())
        dims = [(M.N, 16), (M.G, 64), (8,)]
        B = 2
        act = torch.tensor([[3], [5]])
        mem0 = torch.randn(B, 1, den.K, den.W)
        frames = [tuple(torch.randn(B, 1, *d) for d in dims) for _ in range(10)]
        fixation = lambda i: torch.tensor([[[1 + i % 7, 1 + (i * 3) % 7]], [[7 - i % 7, 7 - (i * 3) % 7]]])
        caches = [den.new_cache(), ref.new_cache()]
        with torch.no_grad():
            for i in range(10):
                for j, (mod, obj) in enumerate(((M, den), (old, ref))):
                    caches[j] = mod.context_pass(obj, frames[i], act, mem0, fixation(i), caches[j], cfg,
                                                 torch.Generator().manual_seed(200 + i))
        assert all(torch.equal(a, b) for x, y in zip(caches[0]["kv"], caches[1]["kv"]) for a, b in zip(x, y))
        out["historical_cache_equal"] = True
        out["complete_cascade"] = []
        for hist in ("empty", "full"):
            cs = [den.new_cache(), ref.new_cache()] if hist == "empty" else caches
            input_grads, param_grads, vals, sampled = [], [], [], []
            for (mod, obj), cache in zip(((M, den), (old, ref)), cs):
                obj.zero_grad(set_to_none=True)
                mem = mem0.clone().requires_grad_()
                z = mod.sample(obj, dims, act, mem, fixation(5), cache, cfg, torch.Generator().manual_seed(13))
                loss = z[1].square().mean()  # fine-view loss must still reach physical conditioning and memory
                loss.backward()
                sampled.append(tuple(t.detach() for t in z)); vals.append(float(loss.detach()))
                input_grads.append(mem.grad.clone())
                param_grads.append({n: p.grad.clone() for n, p in obj.named_parameters() if p.grad is not None})
            gdiff = float((sampled[0][1] - sampled[1][1]).abs().max())
            assert gdiff < 3e-6
            assert torch.equal(sampled[0][0], sampled[1][0]) and torch.equal(sampled[0][2], sampled[1][2])
            gd = compare_grads(param_grads[0], param_grads[1])
            mi = compare_grads({"memory": input_grads[0]}, {"memory": input_grads[1]})
            assert float(input_grads[0].abs().max()) > 0
            assert float(param_grads[0]["inp.0.weight"].abs().max()) > 0
            out["complete_cascade"].append({"history": hist, "physical_equal": True, "g_max_abs": gdiff,
                                             "losses": vals, "param_gradients": gd, "memory_gradients": mi,
                                             "physical_input_projection_gradient_nonzero": True})
            del param_grads
        # A new local cache per sampled frame, one commit, then episode reset.
        sequential = []
        with torch.no_grad():
            for t in range(4):
                if t == 2:
                    caches = [den.new_cache(), ref.new_cache()]
                before = [c["t"] for c in caches]
                zs = []
                for j, (mod, obj) in enumerate(((M, den), (old, ref))):
                    z = mod.sample(obj, dims, act, mem0, fixation(t), caches[j], cfg, torch.Generator().manual_seed(60 + t))
                    assert caches[j]["t"] == before[j]
                    zs.append(z)
                    caches[j] = mod.context_pass(obj, z, act, mem0, fixation(t), caches[j], cfg,
                                                 torch.Generator().manual_seed(160 + t))
                    assert caches[j]["t"] == before[j] + 1
                d = max(float((a - b).abs().max()) for a, b in zip(*zs))
                assert d < 1e-5
                sequential.append({"frame": t, "episode_reset": t == 2, "max_abs_difference": d,
                                   "cache_t": [c["t"] for c in caches]})
        out["successive_frames"] = sequential

        # Actual launcher's wiring/identity, substituting only the expensive training call.
        L = importlib.import_module("artifacts.experiments.20261101_p1f15.train_p1f15")
        control = torch.load(L.CONTROL, map_location="cpu", weights_only=False)
        control_cfg, control_seed = control["cfg"], control["world_seed"]; del control
        configured = L.recipe(TR.load_cfg())
        assert L.declared(configured) == L.declared(control_cfg) and control_seed == L.WORLD_SEED
        assert configured["heads"]["pixel_decoder"]["mean_loss"] == "faithful"
        assert "tsp_mean_loss" not in configured["heads"]["pixel_decoder"]
        assert "guided" not in configured["p1"]
        calls, orig_p1, orig_load, argv = [], TR.p1, torch.load, sys.argv
        TR.p1 = lambda *args, **kwargs: calls.append((args, kwargs))
        torch.load = lambda *args, **kwargs: {"cfg": control_cfg, "world_seed": control_seed}
        os.environ["MAMBA_DETERMINISTIC"] = "1"
        directory = Path(td) / "launcher"
        try:
            sys.argv = [str(Path(L.__file__)), str(directory), "--updates", "25", "--no-checkpoints"]
            L.main()
            assert calls[0][0][0] == configured and calls[0][0][1] == 1
            assert calls[0][0][3] == 25 and calls[0][0][-1] is False
            L.main()
            identity = json.loads((directory / "identity.json").read_text())
            identity["recipe"] = "altered"
            (directory / "identity.json").write_text(json.dumps(identity))
            try:
                L.main(); raise RuntimeError("accepted altered identity")
            except AssertionError as e:
                assert "different identity" in str(e)
            assert len(calls) == 2
            out["launcher_cpu_stub"] = {"config_matches_declared_changes_only": True, "faithful_tsp_and_reconstruction": True,
                                         "no_guided_stream_setting": True, "correct_call_into_native_p1": True,
                                         "repeated_identity_accepted": True, "altered_identity_rejected": True,
                                         "scope": "wiring/identity only; TR.p1 replaced, no training performed"}
        finally:
            TR.p1, torch.load, sys.argv = orig_p1, orig_load, argv
    out["source_changes_since_start"] = [p for p, h in sources.items() if hashlib.sha256(Path(p).read_bytes()).hexdigest() != h]
    (HERE / "checks.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
